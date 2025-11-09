import asyncio
import os
import pandas as pd
from binance import AsyncClient
from binance.exceptions import BinanceAPIException
from core.binance_client import BinanceClient
from loguru import logger
import sys

# --- Конфігурація логера ---
logger.remove()
logger.add(sys.stderr, level="INFO")

async def get_top_n_symbols(n: int = 30) -> list[str]:
    """
    Отримує топ N символів Binance Futures за 24-годинним обсягом торгів.
    """
    logger.info(f"Отримання топ {n} символів за обсягом торгів...")
    binance_client = BinanceClient()
    async with binance_client as client:
        tickers = await client.get_futures_ticker()
        
        # Фільтруємо тільки USDT пари і сортуємо за quoteVolume
        usdt_pairs = [t for t in tickers if t['symbol'].endswith('USDT') and float(t['quoteVolume']) > 0]
        sorted_pairs = sorted(usdt_pairs, key=lambda x: float(x['quoteVolume']), reverse=True)
        
        top_symbols = [t['symbol'] for t in sorted_pairs[:n]]
        logger.info(f"Знайдено топ {n} символів: {top_symbols}")
        return top_symbols

async def fetch_data(symbol: str, interval: str, start_date: str, end_date: str, data_path: str):
    """
    Завантажує історичні дані з Binance та зберігає їх у CSV-файл.
    """
    if os.path.exists(data_path):
        logger.info(f"Дані для {symbol} {interval} вже існують за шляхом: {data_path}. Пропускаємо завантаження.")
        return
    
    logger.info(f"Завантаження історичних даних для {symbol} {interval} з {start_date} по {end_date}...")
    binance_client = BinanceClient()
    async with binance_client as client:
        async_client = client.get_async_client()
        klines = await async_client.get_historical_klines(
            symbol=symbol,
            interval=interval,
            start_str=start_date,
            end_str=end_date
        )
        logger.success(f"Завантажено {len(klines)} свічок.")
        
        # Створення DataFrame та збереження у файл
        df = pd.DataFrame(klines, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume', 'close_time', 'quote_asset_volume', 'number_of_trades', 'taker_buy_base_asset_volume', 'taker_buy_quote_asset_volume', 'ignore'])
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        for col in ['open', 'high', 'low', 'close', 'volume', 'quote_asset_volume', 'taker_buy_base_asset_volume', 'taker_buy_quote_asset_volume']:
            df[col] = pd.to_numeric(df[col])
        
        # Збереження даних
        os.makedirs(os.path.dirname(data_path), exist_ok=True)
        df.to_csv(data_path, index=False)
        logger.info(f"Дані збережено у файл: {data_path}")
        return df

async def main():
    start_date = "2025-01-01"
    end_date = "2025-11-07" # Today's date
    intervals = ["1s", "1m", "3m", "5m", "15m", "1h", "4h"]

    top_symbols = await get_top_n_symbols(n=50)

    for symbol in top_symbols:
        for interval in intervals:
            data_path = os.path.join('backtesting', 'data', f"{symbol}_{interval}.csv")
            try:
                await fetch_data(symbol, interval, start_date, end_date, data_path)
            except BinanceAPIException as e:
                logger.warning(f"Помилка завантаження даних для {symbol} {interval}: {e}")
            logger.info("-" * 80)

if __name__ == "__main__":
    asyncio.run(main())
