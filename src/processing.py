"""Загрузка и предобработка данных Яндекс Афиши.

Модуль повторяет логику первой части проекта: SQL-выгрузку из базы,
конвертацию валют и базовую чистку данных.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import ClassVar

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import URL, Engine, create_engine

logger = logging.getLogger(__name__)


class DataProcessor:
    """Загрузка и предобработка данных Яндекс Афиши.

    Attributes:
        data_dir: Каталог с вспомогательными CSV-файлами.
        data: Текущая выгрузка заказов.
        rates: Курсы тенге за 2024 год.
    """

    QUERY = """
        SELECT
            user_id,
            device_type_canonical,
            order_id,
            created_dt_msk AS order_dt,
            created_ts_msk AS order_ts,
            currency_code,
            revenue,
            tickets_count,
            created_dt_msk::date
                - LAG(created_dt_msk::date) OVER (
                      PARTITION BY user_id ORDER BY created_ts_msk
                  ) AS days_since_prev,
            event_id,
            event_type_main,
            service_name,
            region_name,
            city_name
        FROM afisha.purchases p
        JOIN afisha.events e USING (event_id)
        JOIN afisha.city c USING (city_id)
        JOIN afisha.regions r USING (region_id)
        WHERE device_type_canonical IN ('mobile', 'desktop')
          AND event_type_main <> 'фильм'
    """

    # Одинаковые заказы с разными order_id: order_id в набор не входит.
    DUP_COLS = [
        'user_id',
        'order_ts',
        'device_type_canonical',
        'service_name',
        'event_id',
        'revenue',
    ]

    def __init__(self, data_dir: str | Path = 'data'):
        # data_dir: Каталог с CSV-файлами, по умолчанию ``data``.
        
        self.data_dir = Path(data_dir)
        self.data: pd.DataFrame | None = None
        self.rates: pd.DataFrame | None = None
        self.profile: pd.DataFrame | None = None

    def _get_engine(self) -> Engine:
        """Создать подключение к базе из переменных окружения.

        """
        load_dotenv()
        url = URL.create(
            'postgresql',
            username=os.getenv('DB_USER'),
            password=os.getenv('DB_PWD'),
            host=os.getenv('DB_HOST'),
            port=int(os.getenv('DB_PORT', '6432')),
            database=os.getenv('DB_NAME'),
        )
        return create_engine(url, connect_args={'sslmode': 'require'})

    def load_data(self) -> pd.DataFrame:
        """Выгрузить SQL-запросом.

        Returns:
            Таблица заказов с интервалом до предыдущего заказа.
        """
        self.data = pd.read_sql(self.QUERY, self._get_engine())
        logger.info(
            'Загружено %s заказов, %s пользователей',
            len(self.data),
            self.data['user_id'].nunique(),
        )
        return self.data

    def load_exchange_rates(self) -> pd.DataFrame:
        """Загрузить курс тенге за 2024 год.

        Returns:
            Таблица с колонками ``data``, ``curs`` и ``nominal``.
        """
        path = self.data_dir / 'final_tickets_tenge_df.csv'
        self.rates = pd.read_csv(path)
        self.rates['data'] = pd.to_datetime(self.rates['data'])
        logger.info('Курс тенге загружен: %s дней', len(self.rates))
        return self.rates

    def remove_duplicates(self) -> pd.DataFrame:
        """Удалить неявные дубликаты заказов.

        Дубликатами считаются строки с совпадением всех полей из
        ``DUP_COLS``: один заказ мог попасть в выгрузку с разными
        ``order_id``.

        Returns:
            Таблица без дубликатов.
        """
        dups = self.data.duplicated(subset=self.DUP_COLS).sum()
        self.data = self.data.drop_duplicates(subset=self.DUP_COLS)
        logger.info('Удалено неявных дубликатов: %s', dups)
        return self.data

    def cast_types(self) -> pd.DataFrame:
        """Привести даты и интервал между заказами к нужным типам.

        Returns:
            Таблица с исправленными типами.
        """
        self.data['order_dt'] = pd.to_datetime(self.data['order_dt'])
        self.data['order_ts'] = pd.to_datetime(self.data['order_ts'])
        self.data['days_since_prev'] = self.data['days_since_prev'].astype('Int64')
        return self.data

    def convert_currency(self) -> pd.DataFrame:
        """Пересчитать выручку в рубли по курсу на дату заказа.

        Для заказов в рублях курс не применяется, для остальных
        используется отношение ``curs / nominal``.

        Returns:
            Таблица с дополнительной колонкой ``revenue_rub``.
        """
        rate_by_date = self.rates.set_index('data')[['curs', 'nominal']]
        df = self.data.merge(
            rate_by_date,
            left_on='order_dt',
            right_index=True,
            how='left',
        )
        no_rate = df['curs'].isna().sum()
        df['revenue_rub'] = df['revenue'].where(
            df['currency_code'] == 'rub',
            df['revenue'] * df['curs'] / df['nominal'],
        )
        logger.info('Заказов без найденного курса: %s', no_rate)
        self.data = df.drop(columns=['curs', 'nominal'])
        return self.data

    def remove_refunds(self) -> pd.DataFrame:
        """Исключить заказы с отрицательной выручкой.

        Returns:
            Таблица только с >= 0 выручкой.
        """
        before = len(self.data)
        self.data = self.data[self.data['revenue_rub'] >= 0]
        logger.info('Исключено возвратов: %s строк', before - len(self.data))
        return self.data

    def filter_revenue_outliers(self) -> pd.DataFrame:
        """Отфильтровать по 99-му перцентилю.

        Returns:
            Таблица без заказов дороже p99.
        """
        p99 = self.data['revenue_rub'].quantile(0.99).round(2)
        before = len(self.data)
        self.data = self.data[self.data['revenue_rub'] <= p99]
        logger.info(
            'p99 выручки: %.2f руб., отфильтровано: %s строк',
            p99, before - len(self.data),
        )
        return self.data

    def preprocess_data(self) -> pd.DataFrame:
        """Выполнить полную предобработку данных.
           Важен порядок вызова методов
        
        Returns:
            Готовая к анализу таблица заказов.
        """
        self.remove_duplicates()
        self.cast_types()
        self.convert_currency()
        self.remove_refunds()
        self.filter_revenue_outliers()
        self.data = self.data.reset_index(drop=True)
        logger.info(
            'Итого после предобработки: %s заказов, %s пользователей',
            len(self.data),
            self.data['user_id'].nunique(),
        )
        return self.data

    def create_profile(self) -> pd.DataFrame:
        """Построить профиль пользователя.

        Returns:
            Профиль: по строке на пользователя, 9 признаков.
        """
        
        df = self.data.sort_values('order_ts').reset_index(drop=True)
        profile = df.groupby('user_id').agg(
            first_order_dt=('order_dt', 'min'),
            last_order_dt=('order_dt', 'max'),
            first_device_type=('device_type_canonical', 'first'),
            first_region=('region_name', 'first'),
            first_event_type=('event_type_main', 'first'),
        )
        profile['total_orders'] = df.groupby('user_id')['order_id'].count()
        profile['avg_revenue_rub'] = (
            df.groupby('user_id')['revenue_rub'].mean().round(2)
        )
        profile['avg_days_between_orders'] = (
            df.groupby('user_id')['days_since_prev'].mean()
        )
        # is_two = 1, если пользователь совершил 2 и более заказа
        profile['is_two'] = (profile['total_orders'] >= 2).astype('int64')
        self.profile = profile
        logger.info(
            'Профиль построен: %s пользователей, доля вернувшихся: %.2f%%',
            len(profile),
            profile['is_two'].mean() * 100,
        )
        return self.profile

    def filter_profile_outliers(self) -> pd.DataFrame:
        """Отфильтровать аномально активные аккаунты.

        Порог — 99-й перцентиль числа заказов: искажает средние.

        Returns:
            Профиль без аномально активных пользователей.
        """
        p99 = self.profile['total_orders'].quantile(0.99)
        before = len(self.profile)
        self.profile = self.profile[self.profile['total_orders'] <= p99]
        logger.info(
            'p99 числа заказов: %s, убрано пользователей: %s, осталось: %s',
            p99,
            before - len(self.profile),
            len(self.profile),
        )
        return self.profile
