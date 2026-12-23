"""Monitor de TENDENCIA BTC/EUR para GitHub Actions (una comprobación al día).
Misma lógica que /trend en Render: SMA100 ±2 % con histéresis + filtro SMA200 al
comprar. Estado en Google Sheets (pestaña Estado_Tendencia) y avisos al bot
dedicado de Telegram. Sale con código 1 si algo falla: GitHub lo marca en rojo
y te manda un correo.
"""
import os
import sys
import json
import time
from datetime import datetime, timezone

import pandas as pd
import requests
import yfinance as yf
import gspread
from google.oauth2.service_account import Credentials

SHEET_ID = os.environ.get("SHEET_ID")
GOOGLE_CREDENTIALS_JSON = os.environ.get("GOOGLE_CREDENTIALS_JSON")


def log(msg: str):
    print(f"[{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


TREND_TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN_TREND")
TREND_TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID_TREND")

TREND_SMA = 100
TREND_SMA_FILTRO = 200     # filtro de la especificación validada: solo para ENTRAR
TREND_BAND = 0.02
TREND_COST = 0.001            # comisión taker usada en los cálculos (0,1%)

TREND_TAB = "Tendencia"
TREND_STATE_TAB = "Estado_Tendencia"
TREND_SUMMARY_TAB = "Tendencia_Resumen"

# Entrada manual inicial con la que se siembra el monitor (arrancas DENTRO):
TREND_SEED_FECHA = "2026-10-06"
TREND_SEED_PRECIO = 75990.0
TREND_SEED_BTC = 0.01315962
TREND_SEED_CAPITAL = 1000.0

TREND_HEADERS = ["Fecha", "Señal", "Cierre €", "SMA100 €", "Distancia",
                 "BTC", "Comisión €", "Capital tras op €", "Resultado",
                 "Estado", "Nº"]

# Orden fijo de los campos en la pestaña Estado_Tendencia (no reordenar a mano):
TREND_STATE_ORDER = ["estado", "fecha_entrada", "precio_entrada",
                     "btc_en_cartera", "capital_efectivo", "num_operaciones",
                     "ultima_comprobacion", "ultima_vela"]


def _esnum(x, dec=0, sign=False):
    """Formatea un número al estilo español (miles con '.', decimales con ',').
    SOLO para mostrar: nunca se usa en valores que luego se vuelven a leer."""
    fmt = f"{{:+,.{dec}f}}" if sign else f"{{:,.{dec}f}}"
    return fmt.format(x).replace(",", "@").replace(".", ",").replace("@", ".")


def trend_send_telegram(text: str, intentos: int = 3) -> bool:
    """Envía el aviso y devuelve True SOLO si Telegram confirma la entrega.
    Ya no se traga el error: quien llama decide qué hacer si falla."""
    if not (TREND_TELEGRAM_TOKEN and TREND_TELEGRAM_CHAT_ID):
        log("[TENDENCIA][ERROR] Faltan TELEGRAM_TOKEN_TREND o TELEGRAM_CHAT_ID_TREND.")
        return False
    url = f"https://api.telegram.org/bot{TREND_TELEGRAM_TOKEN}/sendMessage"
    for i in range(1, intentos + 1):
        try:
            resp = requests.post(url, json={"chat_id": TREND_TELEGRAM_CHAT_ID, "text": text}, timeout=15)
            if resp.ok and resp.json().get("ok"):
                log(f"[TENDENCIA] Aviso de Telegram enviado (intento {i}).")
                return True
            log(f"[TENDENCIA][ERROR] Telegram respondió {resp.status_code}: {resp.text[:300]}")
        except Exception as e:
            log(f"[TENDENCIA][ERROR] Envío a Telegram falló (intento {i}): {e}")
        if i < intentos:
            time.sleep(3 * i)
    return False


class TrendAvisoError(Exception):
    """El cambio de estado NO se ha guardado porque el aviso no llegó."""


def _serie_binance(url, dias):
    params = {"symbol": "BTCEUR", "interval": "1d", "limit": dias}
    resp = requests.get(url, params=params, timeout=20)
    resp.raise_for_status()
    df = pd.DataFrame(resp.json()).iloc[:, [0, 4]]
    df.columns = ["t", "close"]
    df["t"] = pd.to_datetime(df["t"], unit="ms", utc=True)
    return df.set_index("t")["close"].astype(float)


def _serie_kraken(dias):
    resp = requests.get("https://api.kraken.com/0/public/OHLC",
                        params={"pair": "XBTEUR", "interval": 1440}, timeout=20)
    resp.raise_for_status()
    js = resp.json()
    if js.get("error"):
        raise ValueError(js["error"])
    filas = next(v for k, v in js["result"].items() if k != "last")
    df = pd.DataFrame(filas).iloc[:, [0, 4]]
    df.columns = ["t", "close"]
    df["t"] = pd.to_datetime(df["t"].astype(int), unit="s", utc=True)
    return df.set_index("t")["close"].astype(float).tail(dias)


def _serie_yfinance(dias):
    d = yf.download("BTC-EUR", interval="1d", period=f"{dias + 40}d", progress=False)
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    if d.index.tz is None:
        d.index = d.index.tz_localize("UTC")
    return d["Close"].astype(float)


FUENTE_USADA = "?"


def trend_fetch_daily(dias: int = 260):
    """(cierre, sma100, sma200, fecha) de la ULTIMA vela diaria CERRADA de BTC/EUR.
    Fuentes en orden: Binance (la del backtest) -> espejo de datos de Binance
    -> Kraken -> yfinance. GitHub corre en EE. UU. y api.binance.com puede
    rechazar esas IP; por eso hay respaldo."""
    global FUENTE_USADA
    intentos = [
        ("Binance", lambda: _serie_binance("https://api.binance.com/api/v3/klines", dias)),
        ("Binance (data-api)", lambda: _serie_binance("https://data-api.binance.vision/api/v3/klines", dias)),
        ("Kraken", lambda: _serie_kraken(dias)),
        ("yfinance", lambda: _serie_yfinance(dias)),
    ]
    serie = None
    for nombre, f in intentos:
        try:
            serie = f()
            FUENTE_USADA = nombre
            log(f"[TENDENCIA] Datos diarios: {nombre} OK ({len(serie)} velas).")
            break
        except Exception as e:
            log(f"[TENDENCIA][AVISO] {nombre} falló: {e}")
    if serie is None:
        raise RuntimeError("Ninguna fuente de datos respondió.")
    hoy = pd.Timestamp.now(tz="UTC").normalize()
    serie = serie[serie.index < hoy].dropna()     # solo velas cerradas
    if len(serie) < TREND_SMA_FILTRO:
        raise ValueError(f"insuficientes velas diarias ({len(serie)}) para SMA{TREND_SMA_FILTRO}")
    ultima = serie.index[-1]
    if ultima < hoy - pd.Timedelta(days=1):
        raise ValueError(f"datos atrasados: última vela cerrada {ultima.date()} ({FUENTE_USADA})")
    sma = serie.rolling(TREND_SMA).mean()
    sma200 = serie.rolling(TREND_SMA_FILTRO).mean()
    return (float(serie.iloc[-1]), float(sma.iloc[-1]), float(sma200.iloc[-1]),
            ultima.strftime("%Y-%m-%d"))


def trend_spreadsheet():
    if gspread is None or not (SHEET_ID and GOOGLE_CREDENTIALS_JSON):
        return None
    info = json.loads(GOOGLE_CREDENTIALS_JSON)
    scopes = ["https://www.googleapis.com/auth/spreadsheets",
              "https://www.googleapis.com/auth/drive"]
    creds = Credentials.from_service_account_info(info, scopes=scopes)
    return gspread.authorize(creds).open_by_key(SHEET_ID)


def trend_ws(sh, title, headers=None, rows=400, cols=12):
    try:
        return sh.worksheet(title)
    except Exception:
        ws = sh.add_worksheet(title=title, rows=rows, cols=cols)
        if headers:
            ws.append_row(headers, value_input_option="RAW")
        return ws


def trend_read_state(sh):
    ws = sh.worksheet(TREND_STATE_TAB)
    estado = {}
    for row in ws.get_all_values():
        if len(row) >= 2 and row[0].strip():
            estado[row[0].strip()] = row[1].strip()
    return estado, ws


def trend_set_state(ws, campo, valor):
    fila = TREND_STATE_ORDER.index(campo) + 1
    ws.update_cell(fila, 2, str(valor))


def trend_update_summary(sh, estado, precio_actual):
    try:
        ws = trend_ws(sh, TREND_SUMMARY_TAB, rows=30, cols=2)
        dentro = estado.get("estado") == "DENTRO"
        btc = float(estado.get("btc_en_cartera") or 0)
        efectivo = float(estado.get("capital_efectivo") or 0)
        if dentro:
            valor = btc * precio_actual
            pl = (precio_actual / float(estado.get("precio_entrada") or precio_actual) - 1) * 100
            valor_txt, pl_txt = f"{_esnum(valor, 2)} €", f"{_esnum(pl, 1, True)} %"
        else:
            valor_txt, pl_txt = f"{_esnum(efectivo, 2)} €", "— (en efectivo)"
        filas = [
            ["Capital inicial", f"{_esnum(TREND_SEED_CAPITAL, 2)} €"],
            ["Fecha inicio", TREND_SEED_FECHA],
            ["Entrada", f"{_esnum(TREND_SEED_PRECIO)} € · {_esnum(TREND_SEED_BTC, 8)} BTC"],
            ["Estado actual", estado.get("estado", "")],
            ["Valor actual", valor_txt],
            ["P/L no realizado", pl_txt],
            ["Operaciones (nº)", estado.get("num_operaciones", "")],
            ["Última actualización", estado.get("ultima_comprobacion", "")],
        ]
        ws.clear()
        for f in filas:
            ws.append_row(f, value_input_option="RAW")
    except Exception as e:
        log(f"[TENDENCIA][AVISO] No se pudo actualizar el resumen: {e}")


def trend_seed_sheets():
    """Crea (si faltan) las tres pestañas y siembra el estado inicial DENTRO con
    la entrada manual. Idempotente: si ya hay estado, no toca nada."""
    sh = trend_spreadsheet()
    if sh is None:
        return "Google Sheets no configurado (faltan SHEET_ID o credenciales)."
    try:
        est, _ = trend_read_state(sh)
        if est.get("estado"):
            return f"Ya estaba sembrado (estado={est.get('estado')}). No se toca nada."
    except Exception:
        pass
    wl = trend_ws(sh, TREND_TAB, headers=TREND_HEADERS)
    wl.append_row([TREND_SEED_FECHA, "COMPRA (MANUAL)", TREND_SEED_PRECIO, "", "",
                   TREND_SEED_BTC, "", round(TREND_SEED_CAPITAL, 2), "", "DENTRO", 1],
                  value_input_option="RAW")
    we = trend_ws(sh, TREND_STATE_TAB, rows=20, cols=2)
    we.clear()
    seed = {"estado": "DENTRO", "fecha_entrada": TREND_SEED_FECHA,
            "precio_entrada": TREND_SEED_PRECIO, "btc_en_cartera": TREND_SEED_BTC,
            "capital_efectivo": 0, "num_operaciones": 1,
            "ultima_comprobacion": "(sin ejecutar aún)"}
    for k in TREND_STATE_ORDER:
        we.append_row([k, str(seed[k])], value_input_option="RAW")
    trend_update_summary(sh, seed, TREND_SEED_PRECIO)
    log("[TENDENCIA] Hojas creadas y sembradas (DENTRO).")
    return ("Sembrado OK: pestañas Tendencia, Estado_Tendencia y Tendencia_Resumen "
            "creadas. Arrancas DENTRO con tu compra manual.")


def trend_msg_venta(cierre, sma, dist, estado, neto, r):
    return (
        "\U0001F534 SEÑAL DE VENTA  ·  Monitor Tendencia\n\n"
        "Cambio de estado: DENTRO → FUERA\n"
        "El cierre diario ha caído un 2% por debajo de la media de 100 días.\n\n"
        f"Cierre:     {_esnum(cierre)} €\n"
        f"SMA100:     {_esnum(sma)} €\n"
        f"Distancia:  {_esnum(dist, 2, True)}%   (umbral de venta: -2,00%)\n\n"
        "➡️ Acción: VENDE TODO el BTC/EUR a mercado.\n"
        "   Tipo de orden: MERCADO (taker ~0,1%).\n\n"
        f"\U0001F4C4 Compraste el {estado.get('fecha_entrada')} a "
        f"{_esnum(float(estado.get('precio_entrada')))} € "
        f"({_esnum(float(estado.get('btc_en_cartera')), 8)} BTC).\n"
        f"   Resultado de esta operación: {_esnum(r, 1, True)}%.\n\n"
        f"\U0001F4B6 Quedas en EFECTIVO: {_esnum(neto, 2)} €.\n"
        "   Esperando la próxima señal de compra.\n\n"
        "Aviso, no orden automática. Revisa antes de operar."
    )


def trend_msg_compra(cierre, sma, dist, efectivo, btc, nop):
    return (
        "\U0001F535 SEÑAL DE COMPRA  ·  Monitor Tendencia\n\n"
        "Cambio de estado: FUERA → DENTRO\n"
        "El cierre diario ha superado la media de 100 días en +2%.\n\n"
        f"Cierre:     {_esnum(cierre)} €\n"
        f"SMA100:     {_esnum(sma)} €\n"
        f"Distancia:  {_esnum(dist, 2, True)}%   (umbral de compra: +2,00%)\n\n"
        "➡️ Acción: COMPRA BTC/EUR a mercado con TODO el capital.\n"
        "   Tipo de orden: MERCADO (taker ~0,1%).\n\n"
        f"\U0001F4B6 Capital disponible: {_esnum(efectivo, 2)} €  →  ~{_esnum(btc, 8)} BTC.\n\n"
        "❌ NO pongas stop-loss. La salida será otra señal de este monitor.\n\n"
        f"Operación de compra nº {nop} del histórico.\n\n"
        "Aviso, no orden automática. Revisa antes de operar."
    )


def trend_latido(est, fecha, cierre, sma, sma200, dist):
    """Mensaje breve diario sin cambio de estado. Si NO llega, sabes que el
    monitor ha fallado (el silencio deja de ser ambiguo)."""
    if est == "DENTRO":
        umbral = f"Venta si cierra < {_esnum(sma * (1 - TREND_BAND))} €"
    else:
        umbral = (f"Compra si cierra > {_esnum(max(sma * (1 + TREND_BAND), sma200))} € "
                  f"(SMA100+2% y SMA200)")
    ok = trend_send_telegram(
        f"\u2705 Tendencia · {fecha} · sin cambio ({est})\n"
        f"Cierre {_esnum(cierre)} € · SMA100 {_esnum(sma)} € ({_esnum(dist, 2, True)}%) · "
        f"SMA200 {_esnum(sma200)} €\n{umbral}\nFuente: {FUENTE_USADA} · GitHub Actions")
    if not ok:
        raise TrendAvisoError("Comprobación hecha, sin cambio, pero el latido no llegó a Telegram.")


def do_trend_check():
    sh = trend_spreadsheet()
    if sh is None:
        return "Google Sheets no configurado."
    try:
        estado, ws_estado = trend_read_state(sh)
    except Exception:
        return "Sin sembrar. Llama primero a /trend_seed."
    if not estado.get("estado"):
        return "Sin sembrar. Llama primero a /trend_seed."

    cierre, sma, sma200, fecha = trend_fetch_daily()
    if estado.get("ultima_vela") == fecha:
        return f"vela {fecha} ya procesada; nada que hacer"
    dist = (cierre / sma - 1) * 100
    ahora = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    wl = trend_ws(sh, TREND_TAB, headers=TREND_HEADERS)

    if estado["estado"] == "DENTRO":
        if cierre < sma * (1 - TREND_BAND):
            precio_ent = float(estado.get("precio_entrada"))
            btc = float(estado.get("btc_en_cartera"))
            bruto = btc * cierre
            fee = bruto * TREND_COST
            neto = bruto - fee
            r = (cierre / precio_ent - 1) * 100
            nop = int(float(estado.get("num_operaciones", 0))) + 1
            # PRIMERO el aviso. Si no llega, NO se toca el estado: mañana se
            # reintentará y /trend devuelve error para que cron-job.org lo marque.
            if not trend_send_telegram(trend_msg_venta(cierre, sma, dist, estado, neto, r)):
                raise TrendAvisoError(f"VENTA detectada ({fecha}, cierre {cierre:.0f}) pero el aviso "
                                      "NO se pudo enviar. Estado sin cambiar (sigue DENTRO).")
            wl.append_row([fecha, "VENTA", round(cierre), round(sma), _esnum(dist, 2, True) + "%",
                           round(btc, 8), round(fee, 2), round(neto, 2), _esnum(r, 1, True) + "%",
                           "FUERA", nop], value_input_option="RAW")
            trend_set_state(ws_estado, "estado", "FUERA")
            trend_set_state(ws_estado, "fecha_entrada", "")
            trend_set_state(ws_estado, "precio_entrada", "")
            trend_set_state(ws_estado, "btc_en_cartera", 0)
            trend_set_state(ws_estado, "capital_efectivo", round(neto, 2))
            trend_set_state(ws_estado, "num_operaciones", nop)
            trend_set_state(ws_estado, "ultima_comprobacion", ahora)
            trend_update_summary(sh, dict(estado, estado="FUERA", capital_efectivo=round(neto, 2),
                                          btc_en_cartera=0, num_operaciones=nop,
                                          ultima_comprobacion=ahora), cierre)
            return f"VENTA enviada a {cierre:.0f} ({r:+.1f}%)."
        trend_set_state(ws_estado, "ultima_comprobacion", ahora)
        trend_update_summary(sh, dict(estado, ultima_comprobacion=ahora), cierre)
        trend_latido("DENTRO", fecha, cierre, sma, sma200, dist)
        return f"sin cambio (DENTRO, cierre {cierre:.0f}, dist {dist:+.2f}%)"

    # estado == FUERA
    if cierre > sma * (1 + TREND_BAND) and cierre > sma200:
        efectivo = float(estado.get("capital_efectivo") or 0)
        fee = efectivo * TREND_COST
        btc = (efectivo - fee) / cierre
        nop = int(float(estado.get("num_operaciones", 0))) + 1
        if not trend_send_telegram(trend_msg_compra(cierre, sma, dist, efectivo, btc, nop)):
            raise TrendAvisoError(f"COMPRA detectada ({fecha}, cierre {cierre:.0f}) pero el aviso "
                                  "NO se pudo enviar. Estado sin cambiar (sigue FUERA).")
        wl.append_row([fecha, "COMPRA", round(cierre), round(sma), _esnum(dist, 2, True) + "%",
                       round(btc, 8), round(fee, 2), round(efectivo, 2), "",
                       "DENTRO", nop], value_input_option="RAW")
        trend_set_state(ws_estado, "estado", "DENTRO")
        trend_set_state(ws_estado, "fecha_entrada", fecha)
        trend_set_state(ws_estado, "precio_entrada", round(cierre, 2))
        trend_set_state(ws_estado, "btc_en_cartera", round(btc, 8))
        trend_set_state(ws_estado, "capital_efectivo", 0)
        trend_set_state(ws_estado, "num_operaciones", nop)
        trend_set_state(ws_estado, "ultima_comprobacion", ahora)
        trend_update_summary(sh, dict(estado, estado="DENTRO", precio_entrada=round(cierre, 2),
                                      btc_en_cartera=round(btc, 8), capital_efectivo=0,
                                      num_operaciones=nop, ultima_comprobacion=ahora), cierre)
        return f"COMPRA enviada a {cierre:.0f}."
    trend_set_state(ws_estado, "ultima_comprobacion", ahora)
    trend_update_summary(sh, dict(estado, ultima_comprobacion=ahora), cierre)
    trend_latido("FUERA", fecha, cierre, sma, sma200, dist)
    return f"sin cambio (FUERA, cierre {cierre:.0f}, dist {dist:+.2f}%)"




def marcar_vela(fecha):
    """Guarda en la fila 8 de Estado_Tendencia la última vela procesada, para
    que la ejecución de respaldo del mismo día no repita nada."""
    ws = trend_spreadsheet().worksheet(TREND_STATE_TAB)
    fila = TREND_STATE_ORDER.index("ultima_vela") + 1
    ws.update_cell(fila, 1, "ultima_vela")
    ws.update_cell(fila, 2, fecha)


ULTIMA_FECHA = None


def main():
    global ULTIMA_FECHA
    modo = sys.argv[1] if len(sys.argv) > 1 else "check"
    if modo == "test":
        return 0 if trend_send_telegram("✅ Prueba del Monitor de Tendencia desde GitHub Actions.") else 1
    res = do_trend_check()
    log(f"[TENDENCIA] {res}")
    if res.startswith("Sin sembrar") or res.startswith("Google Sheets no"):
        return 1
    if "ya procesada" not in res:
        marcar_vela(ULTIMA_FECHA)
    return 0


if __name__ == "__main__":
    _orig = trend_fetch_daily

    def trend_fetch_daily(*a, **k):          # recuerda la fecha procesada
        global ULTIMA_FECHA
        r = _orig(*a, **k)
        ULTIMA_FECHA = r[3]
        return r
    try:
        sys.exit(main())
    except Exception as e:
        log(f"[TENDENCIA][ERROR] {type(e).__name__}: {e}")
        sys.exit(1)
