"""Descarga las velas diarias de BTCUSDT desde la API pública de Binance.

Periodo fijo: desde la primera vela de BTCUSDT en Binance (2017-08-17) hasta la
vela del 2026-11-16 (UTC), inclusive. La fecha de corte es fija para que el
experimento sea reproducible.

Uso:
    python src/descargar_binance.py
"""
from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

SYMBOL = "BTCUSDT"
INTERVAL = "1d"
START = "2017-08-17"
END_INCLUSIVE = "2026-11-16"  # última vela diaria incluida (UTC)
ENDPOINTS = (
    "https://api.binance.com/api/v3/klines",
    "https://data-api.binance.vision/api/v3/klines",  # espejo público de solo lectura
)
COLUMNS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
           "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore"]

RAIZ = Path(__file__).resolve().parents[1]
SALIDA = RAIZ / "data" / "dataset.csv"
META = RAIZ / "data" / "dataset_meta.json"


def _ms(fecha: str) -> int:
    return int(datetime.strptime(fecha, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000)


def descargar(url: str) -> list:
    inicio = _ms(START)
    fin = _ms(END_INCLUSIVE)  # open_time de la última vela incluida
    filas: list = []
    while inicio <= fin:
        params = {"symbol": SYMBOL, "interval": INTERVAL, "startTime": inicio,
                  "endTime": fin, "limit": 1000}
        r = requests.get(url, params=params, timeout=30)
        r.raise_for_status()
        datos = r.json()
        if not datos:
            break
        filas.extend(datos)
        inicio = datos[-1][0] + 86_400_000  # avanza un día
        time.sleep(0.2)  # respeta el límite de peticiones
    return filas


def main() -> None:
    ultimo_error = None
    for url in ENDPOINTS:
        try:
            filas = descargar(url)
            fuente = url
            break
        except requests.RequestException as e:  # se prueba el espejo
            ultimo_error = e
    else:
        raise RuntimeError(f"No fue posible descargar de Binance: {ultimo_error}")

    df = pd.DataFrame(filas, columns=COLUMNS)
    df["date"] = pd.to_datetime(df["open_time"], unit="ms", utc=True).dt.strftime("%Y-%m-%d")
    for c in ["open", "high", "low", "close", "volume", "quote_volume"]:
        df[c] = df[c].astype(float)
    df["trades"] = df["trades"].astype(int)
    df = df[["date", "open", "high", "low", "close", "volume", "quote_volume", "trades"]]
    df = df.drop_duplicates("date").sort_values("date").reset_index(drop=True)

    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(SALIDA, index=False, lineterminator="\n")
    sha = hashlib.sha256(SALIDA.read_bytes()).hexdigest()
    fechas = pd.to_datetime(df["date"])
    faltantes = pd.date_range(fechas.min(), fechas.max(), freq="D").difference(fechas)
    meta = {
        "fuente": fuente, "simbolo": SYMBOL, "intervalo": INTERVAL,
        "inicio": df["date"].iloc[0], "fin": df["date"].iloc[-1], "filas": len(df),
        "dias_faltantes": [d.strftime("%Y-%m-%d") for d in faltantes],
        "sha256_csv": sha,
        "descargado_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    META.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
