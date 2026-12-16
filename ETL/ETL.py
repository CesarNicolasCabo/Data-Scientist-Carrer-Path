# -*- coding: utf-8 -*-
"""
Ejemplo de un ETL que consume 3 fuentes distintas: CSV, API y DB.
    * El archivo .csv fue generado localmente y contiene informacion en crudo 
    especificamente preparada para este proyecto.
    
    * La API es una API publica; especificamente se selecciono una API que contiene
    datos limpios de estudiantes.
    
    * La base de datos utilizada es Neon, una postgresSQL creada especificamente
    para este proyecto con datos limpios.
    
@author: Cesar Nicolas Cabo.
"""

#%% IMPORTS

import logging
import os
from dotenv import load_dotenv
import pandas as pd
import requests
import numpy as np
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sklearn.preprocessing import MinMaxScaler, StandardScaler

#%% CARGA DE CONFIGURACION INICIAL

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_initial_config() -> dict[str, str]:
    logger.info("Obteniendo variables de entorno")
    load_dotenv()
    return {
        "csv_path": os.getenv("CSV_PATH", ""),
        "api_url": os.getenv("API_URL", ""),
        "db_url": os.getenv("DATABASE_URL", ""),
    }


#%% CARGA DE DATOS

def extract_raw_data_from_csv(csv_path: str) -> pd.DataFrame:
    logger.info("Extrayendo data del archivo: %s", csv_path)
    return pd.read_csv(
        csv_path,
        dtype=str, # Indica que las columnas se lean como texto; evita que pandas altere datos que parecen números pero no lo son como DNI, zip code, quitar 0 al principio de un numero, etc.
        keep_default_na=True,
        na_values=["", "NA", "N/A", "null", "NULL", "None", "nan", "NaN"]
    )


def extract_data_from_public_api(api_url: str, timeout: int = 15) -> pd.DataFrame:
    if not api_url:
        logger.info("No existe una API_URL configurada; salteando la extraccion de datos de la API.")
        return pd.DataFrame()

    logger.info("Extrayendo datos de API: %s", api_url)
    response = requests.get(api_url, timeout=timeout)
    response.raise_for_status()
    payload = response.json()

    api_df = pd.json_normalize(payload) # Normaliza campos anidados (como address.city) a columnas planas
    return api_df[["id", "name", "email", "address.city"]]


def load_data_from_db(engine: Engine) -> pd.DataFrame:
    query = text(
        """
        SELECT course_id, study_track, course_name, instructor
        FROM courses
        """
    )
    logger.info("Intentando conectarse a la base de datos")
    with engine.connect() as conn:
        logger.info("Conexion con base de datos establecida")
        return pd.read_sql(query, conn)


#%% INICIO DE TRANSFORMACION DE DATOS

def transform_csv_data(raw_df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Inicio de transformacion de datos del .csv: (%d rows)", len(raw_df))
    df = raw_df.copy()

    logger.info("Normalizando nombres de columnas")
    df.columns = [col.strip().lower().replace(" ", "_") for col in df.columns]

    logger.info("Eliminando filas duplicadas")
    df = df.drop_duplicates()

    logger.info("Inicio de eliminacion de simbolos y caracteres extraños")
    for text_value in ["student_name", "study_track", "notes"]:
        if text_value in df.columns:
            df[text_value] = clean_weird_symbols(df[text_value])
            df[text_value] = df[text_value].replace({"": pd.NA, "nan": pd.NA})

    logger.info("Inicio de limpieza de datos numericos")
    df["session_id"] = clean_numeric_with_symbols(df["session_id"]).astype("Int64") # Forzar el ID cin decimales.
    df["age"] = clean_numeric_with_symbols(df["age"])
    df["hours_studied"] = clean_numeric_with_symbols(df["hours_studied"])
    df["score"] = clean_numeric_with_symbols(df["score"])

    # TODO: Refactorizar logica
    # Detectar outliers con reglas de dominio antes de limpiarlos
    df["is_outlier_age"] = (df["age"] < 17) | (df["age"] > 100)
    df["is_outlier_hours"] = (df["hours_studied"] < 0) | (df["hours_studied"] > 24)
    df["is_outlier_score"] = (df["score"] < 0) | (df["score"] > 100)

    # TODO: Revisar si es la mejor forma de hacerlo
    # Reemplazar outliers por NaN para tratarlos como valores faltantes.
    df.loc[df["is_outlier_age"], "age"] = np.nan
    df.loc[df["is_outlier_hours"], "hours_studied"] = np.nan
    df.loc[df["is_outlier_score"], "score"] = np.nan

    # Tratar nulos y faltantes en texto y variables numéricas
    df["student_name"] = df["student_name"].fillna("Unknown Student")
    df["study_track"] = df["study_track"].fillna("Unknown Track")

    # Imputar con la mediana para evitar sesgo por valores extremos, ya que la mediana es mejor que la media en estos casos de outliers.
    for column in ["age", "hours_studied", "score"]:
        if df[column].notna().any(): # Si todos los valores de la columna fueran nulos, no habria mediana para imputar.
            df[column] = df[column].fillna(df[column].median()).round(2)
    
    # Eliminar nulos y duplicados de la columna de IDs
    df = df.dropna(subset=["session_id"])
    df = df["session_id"].drop_duplicates(subset=["session_id"],keep="last")

    # One-Hot Encoding sobre la variable categórica study_track
    new_encoded_dataframe = pd.get_dummies(
        df["study_track"],
        prefix="track",
        dtype=int,
    )
    df = pd.concat([df, new_encoded_dataframe], axis=1) # axis = 1 es para unir por columnas (de izquierda a derecha, alineando por el índice de fila); axis=0 sería unir por filas (una tabla debajo de la otra).

    # Normalización (0 a 1) y Estandarización (Z-score) sobre variables numéricas
    for numeric_column in ["age", "hours_studied", "score"]:
        df[f"{numeric_column}_norm"] = min_max_normalize(df[numeric_column])
        df[f"{numeric_column}_std"] = z_score_standardize(df[numeric_column])

    return df.reset_index(drop=True) # Re armo nuevos indices y borro los viejos.


#%% FUNCIONES INTERNAS

def clean_weird_symbols(series: pd.Series) -> pd.Series:
    return (
        series.astype("string") # Convierte lo que venga a texto asi aplico regex.
        .str.replace(r"[\x00-\x1f\x7f]", "", regex=True) # Borra caracteres de control invisibles o no imprimibles.
        .str.replace(r"[#™️€]", "", regex=True) # Reemplaza esos simbolos especificos por nada.
        .str.replace(r"\s+", " ", regex=True) # Achica uno o más espacios en blanco seguidos a un solo espacio.
        .str.strip()
    )


def clean_numeric_with_symbols(series: pd.Series) -> pd.Series:
    cleaned = (
        series.astype("string")
        .str.replace(r"[^0-9.\-]", "", regex=True) # Borra todo lo que no sea un dígito, puntos y signos menos.
        .replace({"": pd.NA, "-": pd.NA, ".": pd.NA})
    )
    return pd.to_numeric(cleaned, errors="coerce") # Si algun numero no puede ser convertido a int o float, coerce no corta el programa sino que lo transforma en NaN.


def min_max_normalize(series: pd.Series, decimals: int = 4) -> pd.Series:
    scaled_serie = MinMaxScaler().fit_transform(series.to_numpy().reshape(-1, 1)).ravel() # Convierte la serie a forma 2D (-1, 1) porque MinMaxScaler lo requiere
    return pd.Series(np.nan_to_num(scaled_serie, nan=0.0), index=series.index, name=series.name).round(decimals)


def z_score_standardize(series: pd.Series, decimals: int = 4) -> pd.Series:
    scaled_serie = StandardScaler().fit_transform(series.to_numpy().reshape(-1, 1)).ravel()
    return pd.Series(np.nan_to_num(scaled_serie, nan=0.0), index=series.index, name=series.name).round(decimals)


#%% UNIR FUENTES DE DATOS

# TODO: Este codigo es muy complejo, simplificar.
def merge_sources( clean_csv_df: pd.DataFrame, api_df: pd.DataFrame, db_df: pd.DataFrame) -> pd.DataFrame:
    merged_df = clean_csv_df.copy()

    logger.info("Uniendo el df del archivo .csv con el df de la db utilizando: study_track")
    if (not db_df.empty and "study_track" in merged_df.columns and "study_track" in db_df.columns):
        merged_df = merged_df.merge(
            db_df,
            on="study_track",
            how="left", # Conserva todas las filas de merged_df (la tabla de la izquierda) y agrega las columnas de db_df (la tabla de la derecha) donde haya coincidencia.
            suffixes=("", "_db"),
        )

    logger.info("Uniendo con el dataframe de la API utilizando: student_name")
    
    required_api_columns = {"name", "id", "email", "address.city"}
    
    if (not api_df.empty and "student_name" in merged_df.columns and required_api_columns.issubset(api_df.columns)):
        api_subset = api_df[["name", "id", "email", "address.city"]].copy()
        api_subset["_match_name"] = (
            api_subset["name"].astype("string").str.strip().str.lower()
        )
        merged_df["_match_name"] = (
            merged_df["student_name"].astype("string").str.strip().str.lower()
        )

        merged_df = (
            merged_df.merge(
                api_subset[["_match_name", "id", "email", "address.city"]].rename(
                    columns={"id": "api_user_id", "address.city": "city"}
                ),
                on="_match_name",
                how="left",
            )
            .drop(columns=["_match_name"])
        )

    return merged_df


#%% EJECUTAR PIPELINE

def run_etl() -> pd.DataFrame:
    config = load_initial_config()
    engine = create_engine(config["db_url"])

    raw_csv_df = extract_raw_data_from_csv(config["csv_path"])
    clean_csv_df = transform_csv_data(raw_csv_df)
    api_df = extract_data_from_public_api(config["api_url"])
    db_df = load_data_from_db(engine)

    final_df = merge_sources(clean_csv_df, api_df, db_df)
    logger.info("ETL finished. Final dataset shape: %s", final_df.shape)
    return final_df


if __name__ == "__main__":
    final_df = run_etl()
    final_df.to_csv("final_dataset.csv", index=False)