import asyncio
import os
import glob
import yaml
import pandas as pd
from binance import AsyncClient
from backtesting.backtester import Backtester
from strategies.ema_trend_following_strategy import EmaTrendFollowingStrategy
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
    logger.info(f"Завантаження історичних даних для {symbol} з {start_date} по {end_date}...")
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

async def run_backtest_from_config(config_path: str, current_symbol: str):
    """
    Запускає бектест на основі конфігураційного файлу.
    """
    logger.info(f"--- Запуск бектесту для конфігурації: {config_path} ---")
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # --- 1. Параметри бектесту ---
    symbol = current_symbol # Use current_symbol instead of config['symbol']
    start_date = config['start_date']
    end_date = config['end_date']
    initial_balance = config['initial_balance']
    
    # Construct data_path dynamically
    kline_interval = config['strategy_params'].get('kline_interval', '15m')
    data_path = os.path.join('backtesting', 'data', f"{symbol}_{kline_interval}.csv")

    strategy_params = config['strategy_params']

    # --- 2. Завантаження даних (з кешу або з Binance) ---
    if os.path.exists(data_path):
        logger.info(f"Завантаження даних з кешу: {data_path}")
        data = pd.read_csv(data_path, parse_dates=['timestamp'], sep=',', dtype={"open": float, "high": float, "low": float, "close": float, "volume": float})
        data.set_index('timestamp', inplace=True)
    else:
        logger.info("Кеш не знайдено. Завантаження даних з Binance...")
        data = await fetch_data(symbol, kline_interval, start_date, end_date, data_path)

    if data.empty:
        logger.error("Не вдалося завантажити дані. Бектестінг зупинено.")
        return

    # --- 3. Ініціалізація ---
    strategy = EmaTrendFollowingStrategy(
        strategy_id=f"EmaTrendFollowing_{symbol}_{os.path.basename(config_path)}",
        symbol=symbol,
        params=strategy_params
    )

    backtester = Backtester(
        strategy=strategy,
        symbol=symbol,
        start_date=start_date,
        end_date=end_date,
        initial_balance=initial_balance
    )

    # --- 4. Запуск ---
    results = await backtester.run(data)
    
    # --- 5. Вивід результатів ---
    logger.info(f"--- Результати для конфігурації: {os.path.basename(config_path)} ---")
    if results:
        for key, value in results.items():
            if isinstance(value, float):
                logger.info(f"{key}: {value:.2f}")
            else:
                logger.info(f"{key}: {value}")
        
        # --- 6. Збереження результатів ---
        results_df = pd.DataFrame([results])
        results_filename = os.path.basename(config_path).replace('.yaml', '_results.csv')
        results_path = os.path.join('backtesting', 'results', results_filename)
        os.makedirs(os.path.dirname(results_path), exist_ok=True)
        results_df.to_csv(results_path, index=False)
        logger.info(f"Результати збережено у файл: {results_path}")

    else:
        logger.warning("Бектест не дав результатів.")


async def main():
    """
    Знаходить усі конфігураційні файли та запускає бектести.
    """
    config_files = glob.glob("backtesting/backtest_configs/*.yaml")
    if not config_files:
        logger.error("Не знайдено файлів конфігурації в 'backtest_configs/'.")
        return

    top_symbols = await get_top_n_symbols(n=30) # Get top 30 symbols

    for symbol in top_symbols:
        logger.info(f"--- Запуск бектестів для символу: {symbol} ---")
        for config_file in config_files:
            await run_backtest_from_config(config_file, symbol) # Pass symbol to run_backtest_from_config
            logger.info("-" * 80)


if __name__ == "__main__":
    asyncio.run(main())