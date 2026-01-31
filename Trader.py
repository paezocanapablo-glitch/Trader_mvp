# -*- coding: utf-8 -*-
import os
import time
import math
import json
import signal
import datetime as dt
import logging
import sqlite3
from functools import wraps
from typing import Optional, Dict, List, Tuple
import platform


import numpy as np
import pandas as pd
import pytz
import schedule
from dotenv import load_dotenv

# Mercados y TA
import yfinance as yf
from ta.trend import SMAIndicator, ADXIndicator
from ta.volatility import AverageTrueRange

# Noticias
import feedparser

# Broker - Alpaca
try:
    from alpaca.trading.client import TradingClient
    from alpaca.trading.requests import MarketOrderRequest
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.data.historical import StockHistoricalDataClient
    ALPACA_AVAILABLE = True
except ImportError:
    ALPACA_AVAILABLE = False
    logging.warning("Alpaca no instalado. Instala con: pip install alpaca-py")

# OpenAI
# OpenAI
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except Exception:
    OpenAI = None
    OPENAI_AVAILABLE = False
    logging.warning("OpenAI SDK no instalado. IA desactivada. Instala con: pip install openai")


# ------------------ Logging Setup ------------------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('trading_bot.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ------------------ Config ------------------
load_dotenv()
TZ = os.getenv("TIMEZONE", "Europe/Madrid")
TZINFO = pytz.timezone(TZ)
import os 
client = OpenAI(api_key=OPENAI_API_KEY) if (OPENAI_API_KEY and OPENAI_AVAILABLE) else None


# Validar credenciales críticas
if not OPENAI_API_KEY:
    logger.warning("OPENAI_API_KEY no encontrada. Modo IA desactivado.")

CONFIG = {
    "UNIVERSE_DAILY": ["AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL"],
    "UNIVERSE_LONG":  ["QQQ", "SPY"],
    "DAILY": {
        "sma_fast": 20, "sma_slow": 50, "adx_window": 14, "adx_min": 18,
        "atr_window": 14, "risk_per_trade": 0.01, "rr": 2.0
    },
    "LONG": {
        "sma_fast": 50, "sma_slow": 200, "atr_window": 14,
        "rebalance_weekday": 0, "rebalance_hour": 12, "rebalance_minute": 5,
        "risk_per_trade": 0.02, "rr": 3.0
    },
    "NEWS": {
        "rss": [
            "https://feeds.a.dj.com/rss/RSSMarketsMain.xml",
            "https://www.marketwatch.com/feeds/topstories"
        ],
        "lookback_hours": 12
    },
    "SCHEDULE": {"daily_hour": 15, "daily_minute": 35},  # 15:35 = cerca de cierre US
    "ALPACA": {
        "api_key": os.getenv("ALPACA_API_KEY"),
        "api_secret": os.getenv("ALPACA_API_SECRET"),
        "paper": os.getenv("ALPACA_PAPER", "true").lower() == "true"
    },
    "CIRCUIT_BREAKER": {
        "max_daily_loss_pct": 0.05,
        "max_consecutive_losses": 3
    }
}

client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

# ------------------ Broker Interface ------------------
class AlpacaBroker:
    """Implementación para Alpaca"""
    
    def __init__(self):
        self.trading_client = None
        self.data_client = None
        self.is_paper = CONFIG["ALPACA"]["paper"]
        self.connected = False
        self.account_info = {}
    
    def connect(self) -> bool:
        try:
            if not ALPACA_AVAILABLE:
                raise RuntimeError("Alpaca no está instalado. Ejecuta: pip install alpaca-py")
            
            api_key = CONFIG["ALPACA"]["api_key"]
            api_secret = CONFIG["ALPACA"]["api_secret"]
            
            if not api_key or not api_secret:
                raise RuntimeError("ALPACA_API_KEY y ALPACA_API_SECRET requeridos en .env")
            
            self.trading_client = TradingClient(
                api_key=api_key,
                secret_key=api_secret,
                paper=self.is_paper
            )
            
            self.data_client = StockHistoricalDataClient(
                api_key=api_key,
                secret_key=api_secret
            )
            
            # Verificar conexión
            account = self.trading_client.get_account()
            self.account_info = {
                'account_number': account.account_number,
                'status': account.status,
                'buying_power': float(account.buying_power),
                'cash': float(account.cash),
                'portfolio_value': float(account.portfolio_value)
            }
            
            self.connected = True
            logger.info(f"✅ Alpaca conectado ({'PAPER' if self.is_paper else 'LIVE'}) - "
                       f"Portfolio: ${self.account_info['portfolio_value']:.2f}")
            return True
            
        except Exception as e:
            logger.error(f"❌ Error conectando a Alpaca: {e}", exc_info=True)
            return False
    
    def get_balance(self) -> float:
        try:
            account = self.trading_client.get_account()
            return float(account.portfolio_value)
        except Exception as e:
            logger.error(f"Error obteniendo balance: {e}")
            return self.account_info.get('portfolio_value', 0.0)
    
    def place_order(self, symbol: str, side: int, quantity: float,
                   sl: Optional[float] = None, tp: Optional[float] = None) -> bool:
        try:
            # Convertir side a OrderSide de Alpaca
            order_side = OrderSide.BUY if side == 1 else OrderSide.SELL
            
            # Orden de mercado principal
            order_data = MarketOrderRequest(
                symbol=symbol,
                qty=int(quantity),  # Alpaca requiere enteros para acciones
                side=order_side,
                time_in_force=TimeInForce.DAY
            )
            
            order = self.trading_client.submit_order(order_data)
            
            logger.info(f"📈 Orden Alpaca: {symbol} {order_side.value} qty={int(quantity)} "
                       f"id={order.id} status={order.status}")
            
            # TODO: Implementar bracket orders para SL/TP
            if sl or tp:
                logger.info(f"   SL={sl:.2f} TP={tp:.2f} - Implementar bracket orders en futuras versiones")
            
            return True
            
        except Exception as e:
            logger.error(f"❌ Error enviando orden a Alpaca: {e}", exc_info=True)
            return False
    
    def disconnect(self):
        logger.info("Desconectando Alpaca...")

# ------------------ Database ------------------
def init_db() -> sqlite3.Connection:
    """Inicializa base de datos para tracking de trades"""
    conn = sqlite3.connect('trading_bot.db')
    conn.execute('''
        CREATE TABLE IF NOT EXISTS trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            symbol TEXT NOT NULL,
            side INTEGER NOT NULL,
            entry REAL NOT NULL,
            sl REAL NOT NULL,
            tp REAL NOT NULL,
            volume REAL NOT NULL,
            ai_bias TEXT,
            ai_risk_mult REAL,
            ai_sl_mult REAL,
            ai_tp_rr REAL,
            ai_notes TEXT,
            result REAL,
            status TEXT NOT NULL,
            strategy TEXT NOT NULL
        )
    ''')
    conn.execute('''
        CREATE TABLE IF NOT EXISTS circuit_breaker_state (
            id INTEGER PRIMARY KEY,
            date TEXT NOT NULL,
            daily_pnl REAL DEFAULT 0.0,
            consecutive_losses INTEGER DEFAULT 0,
            initial_balance REAL
        )
    ''')
    conn.commit()
    logger.info("✅ Base de datos inicializada")
    return conn

def save_trade(conn: sqlite3.Connection, trade_data: Dict) -> int:
    """Guarda trade en DB y retorna ID"""
    cursor = conn.execute('''
        INSERT INTO trades 
        (timestamp, symbol, side, entry, sl, tp, volume, ai_bias, ai_risk_mult, 
         ai_sl_mult, ai_tp_rr, ai_notes, status, strategy)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        trade_data['timestamp'], trade_data['symbol'], trade_data['side'],
        trade_data['entry'], trade_data['sl'], trade_data['tp'], trade_data['volume'],
        trade_data.get('ai_bias'), trade_data.get('ai_risk_mult'),
        trade_data.get('ai_sl_mult'), trade_data.get('ai_tp_rr'),
        trade_data.get('ai_notes'), trade_data['status'], trade_data['strategy']
    ))
    conn.commit()
    return cursor.lastrowid

# ------------------ Circuit Breaker ------------------
class CircuitBreaker:
    """Protección contra pérdidas excesivas"""
    
    def __init__(self, conn: sqlite3.Connection, max_daily_loss: float, max_consecutive: int):
        self.conn = conn
        self.max_daily_loss = max_daily_loss
        self.max_consecutive = max_consecutive
        self._init_daily_state()
    
    def _init_daily_state(self):
        today = now_local().strftime('%Y-%m-%d')
        cursor = self.conn.execute(
            'SELECT * FROM circuit_breaker_state WHERE date = ?', (today,)
        )
        state = cursor.fetchone()
        
        if not state:
            self.conn.execute('''
                INSERT INTO circuit_breaker_state (date, daily_pnl, consecutive_losses, initial_balance)
                VALUES (?, 0.0, 0, NULL)
            ''', (today,))
            self.conn.commit()
    
    def can_trade(self, current_balance: float) -> Tuple[bool, str]:
        """Verifica si se puede tradear"""
        today = now_local().strftime('%Y-%m-%d')
        cursor = self.conn.execute(
            'SELECT * FROM circuit_breaker_state WHERE date = ?', (today,)
        )
        row = cursor.fetchone()
        
        if not row:
            return True, "OK"
        
        _, date, daily_pnl, consecutive_losses, initial_balance = row
        
        if initial_balance is None:
            self.conn.execute(
                'UPDATE circuit_breaker_state SET initial_balance = ? WHERE date = ?',
                (current_balance, today)
            )
            self.conn.commit()
            initial_balance = current_balance
        
        daily_loss_pct = (initial_balance - current_balance) / initial_balance
        if daily_loss_pct >= self.max_daily_loss:
            msg = f"🔴 Circuit breaker: Pérdida diaria {daily_loss_pct*100:.1f}% >= {self.max_daily_loss*100}%"
            logger.critical(msg)
            return False, msg
        
        if consecutive_losses >= self.max_consecutive:
            msg = f"⚠️ Circuit breaker: {consecutive_losses} pérdidas consecutivas"
            logger.warning(msg)
            return False, msg
        
        return True, "OK"

# ------------------ Utils ------------------
def now_local() -> dt.datetime:
    return dt.datetime.now(TZINFO)

def rate_limit(calls_per_minute: int = 20):
    """Decorator para limitar llamadas a APIs"""
    min_interval = 60.0 / calls_per_minute
    last_call = [0.0]
    
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            elapsed = time.time() - last_call[0]
            if elapsed < min_interval:
                time.sleep(min_interval - elapsed)
            last_call[0] = time.time()
            return func(*args, **kwargs)
        return wrapper
    return decorator

# ------------------ Datos ------------------
def get_history(symbol: str, period: str = "6mo", interval: str = "1d") -> Optional[pd.DataFrame]:
    """Descarga datos históricos"""
    try:
        df = yf.download(symbol, period=period, interval=interval, auto_adjust=True, progress=False)
        if df is None or df.empty:
            logger.warning(f"⚠️ Sin datos para {symbol}")
            return None
        return df.dropna()
    except Exception as e:
        logger.error(f"❌ Error descargando datos de {symbol}: {e}")
        return None

def trend_signals(df: pd.DataFrame, sma_fast: int, sma_slow: int,
                  adx_window: int, adx_min: float) -> pd.DataFrame:
    """Calcula señales de tendencia"""
    signal_df = df.copy()
    signal_df["sma_fast"] = SMAIndicator(signal_df["Close"], window=sma_fast).sma_indicator()
    signal_df["sma_slow"] = SMAIndicator(signal_df["Close"], window=sma_slow).sma_indicator()
    
    adx = ADXIndicator(signal_df["High"], signal_df["Low"], signal_df["Close"], window=adx_window)
    signal_df["adx"] = adx.adx()
    signal_df["signal"] = 0
    
    signal_df.loc[(signal_df["sma_fast"] > signal_df["sma_slow"]) &
                  (signal_df["adx"] >= adx_min), "signal"] = 1
    signal_df.loc[(signal_df["sma_fast"] < signal_df["sma_slow"]) &
                  (signal_df["adx"] >= adx_min), "signal"] = -1
    
    return signal_df

def atr_levels(df: pd.DataFrame, atr_window: int, rr: float,
               side: int, sl_mult: float = 1.5) -> Tuple[float, float, float, float]:
    """Calcula niveles de entrada, SL, TP basados en ATR"""
    atr = AverageTrueRange(df["High"], df["Low"], df["Close"],
                          window=atr_window).average_true_range().iloc[-1]
    price = df["Close"].iloc[-1]
    
    if side == 1:
        sl = price - sl_mult * atr
        tp = price + rr * (price - sl)
    else:
        sl = price + sl_mult * atr
        tp = price - rr * (sl - price)
    
    return float(price), float(sl), float(tp), float(atr)

# ------------------ Noticias ------------------
def fetch_rss_titles(hours: int) -> List[str]:
    """Descarga títulos RSS recientes"""
    cutoff = now_local() - dt.timedelta(hours=hours)
    titles = []
    
    for url in CONFIG["NEWS"]["rss"]:
        try:
            feed = feedparser.parse(url)
            for entry in feed.entries:
                pub_date = None
                
                for date_key in ("published_parsed", "updated_parsed"):
                    if hasattr(entry, date_key) and getattr(entry, date_key):
                        pub_date = dt.datetime(*getattr(entry, date_key)[:6],
                                              tzinfo=pytz.utc).astimezone(TZINFO)
                        break
                
                if pub_date and pub_date < cutoff:
                    continue
                
                title = getattr(entry, "title", "")
                if title:
                    titles.append(title.strip())
                    
        except Exception as e:
            logger.error(f"Error parseando RSS {url}: {e}")
            continue
    
    return titles[:60]

# ------------------ OpenAI análisis ------------------
AI_SYSTEM = (
    "Eres un asistente de trading cuantitativo. Devuelves SOLO JSON válido.\n"
    "Entrada: señales técnicas recientes + titulares de noticias.\n"
    "Salida: {"
    "  \"market_bias\": \"bullish|bearish|neutral\","
    "  \"risk_multiplier\": number,  # 0.5..1.5"
    "  \"sl_atr_mult\": number,      # 1.0..2.5"
    "  \"tp_rr\": number,            # 1.0..4.0"
    "  \"notes\": \"string breve\""
    "}\n"
    "Nunca incluyas texto fuera del JSON."
)

@rate_limit(calls_per_minute=20)
def ai_enhance(symbol: str, tech_snapshot: Dict, titles: List[str]) -> Dict:
    """Pide a OpenAI ajuste de riesgo/SL/TP"""
    if not client:
        return {
            "market_bias": "neutral",
            "risk_multiplier": 1.0,
            "sl_atr_mult": 1.5,
            "tp_rr": tech_snapshot.get("rr", 2.0),
            "notes": "IA desactivada"
        }
    
    user_content = {
        "symbol": symbol,
        "tech": tech_snapshot,
        "recent_titles": titles[:30]
    }
    
    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0.2,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": AI_SYSTEM},
                {"role": "user", "content": json.dumps(user_content, ensure_ascii=False)}
            ]
        )
        
        ai_response = json.loads(resp.choices[0].message.content)
        
        ai_response["risk_multiplier"] = float(np.clip(ai_response.get("risk_multiplier", 1.0), 0.5, 1.5))
        ai_response["sl_atr_mult"] = float(np.clip(ai_response.get("sl_atr_mult", 1.5), 1.0, 2.5))
        ai_response["tp_rr"] = float(np.clip(ai_response.get("tp_rr", tech_snapshot.get("rr", 2.0)), 1.0, 4.0))
        ai_response["market_bias"] = ai_response.get("market_bias", "neutral")
        ai_response["notes"] = ai_response.get("notes", "")
        
        return ai_response
        
    except Exception as e:
        logger.error(f"Error en llamada OpenAI: {e}")
        return {
            "market_bias": "neutral", "risk_multiplier": 1.0,
            "sl_atr_mult": 1.5, "tp_rr": tech_snapshot.get("rr", 2.0),
            "notes": f"Error: {str(e)[:50]}"
        }

# ------------------ Ejecución ------------------
def calc_size(balance: float, risk_perc: float, entry: float, sl: float) -> float:
    """Calcula tamaño de posición"""
    if sl is None or sl == entry:
        return 0.0
    
    risk_amount = balance * risk_perc
    per_unit = abs(entry - sl)
    
    if per_unit <= 0:
        return 0.0
    
    # Para acciones usamos shares, redondear a entero
    shares = max(1, math.floor(risk_amount / per_unit))
    return float(shares)

# ------------------ Sesión DIARIA ------------------
def run_daily():
    """Ejecuta estrategia diaria"""
    logger.info(f"\n{'='*60}")
    logger.info(f"🚀 SESIÓN DIARIA - {now_local().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"{'='*60}\n")
    
    db_conn = init_db()
    circuit_breaker = CircuitBreaker(
        db_conn,
        CONFIG["CIRCUIT_BREAKER"]["max_daily_loss_pct"],
        CONFIG["CIRCUIT_BREAKER"]["max_consecutive_losses"]
    )
    
    # Obtener noticias
    titles = fetch_rss_titles(CONFIG["NEWS"]["lookback_hours"])
    logger.info(f"📰 Títulos de noticias recopilados: {len(titles)}")
    
    # Inicializar broker
    broker = AlpacaBroker()
    if not broker.connect():
        logger.error("❌ No se pudo conectar al broker. Abortando.")
        db_conn.close()
        return
    
    balance = broker.get_balance()
    logger.info(f"💰 Balance actual: ${balance:.2f}\n")
    
    # Verificar circuit breaker
    can_trade, reason = circuit_breaker.can_trade(balance)
    if not can_trade:
        logger.warning(f"⛔ Trading detenido: {reason}")
        broker.disconnect()
        db_conn.close()
        return
    
    # Iterar sobre universo de símbolos
    for symbol in CONFIG["UNIVERSE_DAILY"]:
        logger.info(f"\n--- Analizando {symbol} ---")
        
        try:
            # Descargar datos históricos
            df = get_history(symbol, period="6mo", interval="1d")
            if df is None or len(df) < 60:
                logger.warning(f"⚠️ {symbol}: Datos insuficientes")
                continue
            
            # Calcular señales técnicas
            params = CONFIG["DAILY"]
            signal_df = trend_signals(
                df,
                params["sma_fast"],
                params["sma_slow"],
                params["adx_window"],
                params["adx_min"]
            )
            
            last_signal = signal_df.iloc[-1]
            side = int(last_signal["signal"])
            
            if side == 0:
                logger.info(f"   ⏸️  Sin señal de trading")
                continue
            
            side_name = "BUY" if side == 1 else "SELL"
            logger.info(f"   📊 Señal: {side_name} | ADX: {last_signal['adx']:.2f}")
            
            # Calcular niveles iniciales
            base_rr = params["rr"]
            entry, sl, tp, atr = atr_levels(
                df,
                params["atr_window"],
                rr=base_rr,
                side=side,
                sl_mult=1.5
            )
            
            # Snapshot técnico para IA
            tech_snapshot = {
                "price": float(entry),
                "rr": float(base_rr),
                "atr": float(atr),
                "adx": float(last_signal["adx"]),
                "sma_fast": float(last_signal["sma_fast"]),
                "sma_slow": float(last_signal["sma_slow"]),
                "side": int(side)
            }
            
            # Ajuste con IA
            ai = ai_enhance(symbol, tech_snapshot, titles)
            logger.info(f"   🤖 AI: {ai['market_bias']} | risk_mult={ai['risk_multiplier']:.2f} | "
                       f"sl_mult={ai['sl_atr_mult']:.2f} | tp_rr={ai['tp_rr']:.2f}")
            
            # Recalcular niveles con parámetros de IA
            entry, sl, tp, atr_now = atr_levels(
                df,
                params["atr_window"],
                rr=ai["tp_rr"],
                side=side,
                sl_mult=ai["sl_atr_mult"]
            )
            
            # Calcular tamaño de posición
            risk_per_trade = params["risk_per_trade"] * ai["risk_multiplier"]
            size = calc_size(balance, risk_per_trade, entry, sl)
            
            if size <= 0:
                logger.info(f"   ⚠️  Tamaño de posición = 0, se omite")
                continue
            
            logger.info(f"   💵 Entry: ${entry:.2f} | SL: ${sl:.2f} | TP: ${tp:.2f} | Size: {int(size)} shares")
            
            # Verificar circuit breaker antes de enviar
            balance = broker.get_balance()
            can_trade, reason = circuit_breaker.can_trade(balance)
            if not can_trade:
                logger.warning(f"⛔ Trading detenido antes de enviar orden: {reason}")
                break
            
            # Enviar orden
            sent = broker.place_order(
                symbol=symbol,
                side=side,
                quantity=size,
                sl=sl,
                tp=tp
            )
            
            # Guardar en base de datos
            trade_row = {
                "timestamp": now_local().isoformat(),
                "symbol": symbol,
                "side": side,
                "entry": entry,
                "sl": sl,
                "tp": tp,
                "volume": size,
                "ai_bias": ai.get("market_bias"),
                "ai_risk_mult": ai.get("risk_multiplier"),
                "ai_sl_mult": ai.get("sl_atr_mult"),
                "ai_tp_rr": ai.get("tp_rr"),
                "ai_notes": ai.get("notes", ""),
                "status": "placed" if sent else "error",
                "strategy": "DAILY_SMA_ADX_ATR"
            }
            trade_id = save_trade(db_conn, trade_row)
            
            if sent:
                logger.info(f"   ✅ Trade ID {trade_id} registrado en DB")
            else:
                logger.error(f"   ❌ Error enviando orden, guardado como error")
            
        except Exception as e:
            logger.error(f"❌ Error procesando {symbol}: {e}", exc_info=True)
            continue
    
    # Finalizar
    broker.disconnect()
    db_conn.close()
    
    logger.info(f"\n{'='*60}")
    logger.info(f"✅ Sesión diaria completada - {now_local().strftime('%H:%M:%S')}")
    logger.info(f"{'='*60}\n")

# ------------------ Main Loop ------------------
def main():
    """Loop principal con scheduling"""
    logger.info("\n" + "="*60)
    logger.info("🤖 TRADING BOT INICIADO")
    logger.info("="*60)
    logger.info(f"Sistema: {platform.system()}")
    logger.info(f"Timezone: {TZ}")
    logger.info(f"Broker: Alpaca ({'PAPER' if CONFIG['ALPACA']['paper'] else 'LIVE'})")
    logger.info(f"Horario trading: {CONFIG['SCHEDULE']['daily_hour']}:{CONFIG['SCHEDULE']['daily_minute']:02d}")
    logger.info(f"Símbolos: {', '.join(CONFIG['UNIVERSE_DAILY'])}")
    logger.info("="*60 + "\n")
    
    # Programar ejecución diaria
    schedule_time = f"{CONFIG['SCHEDULE']['daily_hour']:02d}:{CONFIG['SCHEDULE']['daily_minute']:02d}"
    schedule.every().day.at(schedule_time).do(run_daily)
    
    logger.info(f"⏰ Próxima ejecución programada: {schedule_time}")
    logger.info("💡 Presiona Ctrl+C para detener\n")
    
    # Ejecutar inmediatamente para testing (comentar en producción)
    logger.info("🔧 Ejecutando sesión de prueba inmediata...")
    run_daily()
    
    # Loop de scheduling
    try:
        while True:
            schedule.run_pending()
            time.sleep(60)  # Chequear cada minuto
    except KeyboardInterrupt:
        logger.info("\n\n🛑 Bot detenido por usuario")
    except Exception as e:
        logger.error(f"❌ Error fatal: {e}", exc_info=True)

if __name__ == "__main__":
    main()