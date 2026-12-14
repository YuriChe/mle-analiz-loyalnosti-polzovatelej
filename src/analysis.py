"""Анализ данных Яндекс Афиши.

Класс ProfileAnalyzer принимает предобработанные заказы из
DataProcessor и воспроизводит исследовательскую часть проекта:
профили пользователей, retention по сегментам, проверку гипотез.
"""

from __future__ import annotations

import logging

import pandas as pd
import phik  # noqa: F401 — включает .phik_matrix у DataFrame

logger = logging.getLogger(__name__)


class ProfileAnalyzer:
    """Анализ профилей пользователей Яндекс Афиши.

    Attributes:
        data: Предобработанные заказы (результат
            ``DataProcessor.preprocess_data()``).
        profile: Профили пользователей.
    """

    def __init__(self, data: pd.DataFrame) -> None:
        """Инициализировать анализатор.

        Args:
            data: Таблица заказов после предобработки.
        """
        self.data = data
        self.profile: pd.DataFrame | None = None

    # Признаки профиля для корреляционного анализа phi_k.
    PHIK_COLS = [
        'first_device_type',
        'first_region',
        'first_event_type',
        'first_order_dow',
        'avg_revenue_rub',
        'avg_days_between_orders',
        'total_orders',
    ]

    def create_profile(self) -> pd.DataFrame:
        """Построить профиль пользователя.

        Returns:
            Профиль: по строке на пользователя, 9 признаков.
        """
        # Сортировка по времени: 'first' ниже — признаки именно
        # первого заказа каждого пользователя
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
        logger.info(
            'Доля вернувшихся после фильтра: %.2f%%',
            self.profile['is_two'].mean() * 100,
        )
        return self.profile

    def segment_users(self, by: str, top: int | None = None) -> pd.DataFrame:
        """Распределить пользователей по сегментам (задача 4.1.1).

        Args:
            by: Признак сегментации профиля, например
                ``first_event_type``.
            top: Оставить столько крупнейших сегментов
                (для «длинного хвоста» регионов).

        Returns:
            Таблица: число пользователей сегмента и их доля.
        """
        seg = self.profile.groupby(by).agg(users=('is_two', 'count'))
        seg['share'] = seg['users'] / seg['users'].sum()
        seg = seg.sort_values('users', ascending=False)
        if top is not None:
            seg = seg.head(top)
        return seg

    def retention_by_segment(
        self, by: str, top: int | None = None,
    ) -> pd.DataFrame:
        """Рассчитать retention по сегментам (задача 4.1.2).

        Args:
            by: Признак сегментации профиля.
            top: Оставить столько крупнейших сегментов.

        Returns:
            Таблица: пользователи, доля вернувшихся и её
            отклонение от среднего по выборке.
        """
        overall = self.profile['is_two'].mean()
        seg = self.profile.groupby(by).agg(
            users=('is_two', 'count'),
            returned=('is_two', 'mean'),
        )
        seg['diff_vs_avg'] = seg['returned'] - overall
        seg = seg.sort_values('users', ascending=False)
        if top is not None:
            seg = seg.head(top)
        return seg

    def check_event_hypothesis(self) -> dict:
        """Проверить гипотезу 1 (задача 4.1.3).

        Гипотеза: начавшие со спорта возвращаются чаще,
        чем начавшие с концертов.

        Returns:
            Размеры сегментов и доли возврата обеих групп.
        """
        profile = self.profile
        sport = profile[profile['first_event_type'] == 'спорт']
        concert = profile[profile['first_event_type'] == 'концерты']
        result = {
            'sport_users': len(sport),
            'sport_returned': sport['is_two'].mean(),
            'concert_users': len(concert),
            'concert_returned': concert['is_two'].mean(),
        }
        logger.info(
            'Гипотеза 1: спорт %.2f%% (%s чел.), концерты %.2f%% (%s чел.)',
            result['sport_returned'] * 100,
            result['sport_users'],
            result['concert_returned'] * 100,
            result['concert_users'],
        )
        return result

    def check_region_hypothesis(self, top: int = 10) -> dict:
        """Проверить гипотезу 2 (задача 4.1.3).

        Гипотеза: в самых активных регионах доля повторных
        заказов выше, чем в остальных.

        Returns:
            Доли возврата в двух разрезах: среднее по регионам
            и доля на уровне пользователей.
        """
        profile = self.profile
        reg = profile.groupby('first_region').agg(
            users=('is_two', 'count'),
            returned=('is_two', 'mean'),
        ).sort_values('users', ascending=False)
        top_regions = reg.head(top)
        rest = reg.iloc[top:]
        in_top = profile['first_region'].isin(top_regions.index)
        result = {
            'top_regions_mean': top_regions['returned'].mean(),
            'rest_regions_mean': rest['returned'].mean(),
            'top_users_share': profile.loc[in_top, 'is_two'].mean(),
            'rest_users_share': profile.loc[~in_top, 'is_two'].mean(),
            'top_users': int(in_top.sum()),
            'rest_users': int((~in_top).sum()),
        }
        logger.info(
            'Гипотеза 2, среднее по регионам: топ-%s — %.2f%%, '
            'остальные — %.2f%%; на уровне пользователей: '
            '%.2f%% против %.2f%%',
            top,
            result['top_regions_mean'] * 100,
            result['rest_regions_mean'] * 100,
            result['top_users_share'] * 100,
            result['rest_users_share'] * 100,
        )
        return result

    def revenue_by_returning(self) -> pd.DataFrame:
        """Сравнить выручку групп возврата (задача 4.2.1).

        Returns:
            Статистика ``avg_revenue_rub`` по группам:
            один заказ против двух и более.
        """
        one = self.profile.loc[
            self.profile['is_two'] == 0, 'avg_revenue_rub'
        ]
        two = self.profile.loc[
            self.profile['is_two'] == 1, 'avg_revenue_rub'
        ]
        logger.info(
            'Медиана выручки: 1 заказ — %.2f руб., 2+ — %.2f руб.',
            one.median(),
            two.median(),
        )
        return pd.DataFrame(
            {'one_order': one.describe(), 'two_plus': two.describe()},
        ).round(2)

    def dow_retention(self) -> pd.DataFrame:
        """Retention по дню недели первого заказа (задача 4.3.1).

        Добавляет в профиль столбец ``first_order_dow``
        (он нужен и для корреляционного анализа).

        Returns:
            Таблица по дням недели: пользователи, доля
            возврата, отклонение от среднего.
        """
        days_ru = {
            0: 'пн', 1: 'вт', 2: 'ср', 3: 'чт',
            4: 'пт', 5: 'сб', 6: 'вс',
        }
        self.profile['first_order_dow'] = (
            self.profile['first_order_dt'].dt.dayofweek.map(days_ru)
        )
        dow = self.profile.groupby('first_order_dow').agg(
            users=('is_two', 'count'),
            returned=('is_two', 'mean'),
        ).reindex(['пн', 'вт', 'ср', 'чт', 'пт', 'сб', 'вс'])
        dow['diff_vs_avg'] = (
            dow['returned'] - self.profile['is_two'].mean()
        )
        return dow

    @staticmethod
    def _orders_segment(orders: int) -> str:
        """Отнести пользователя к сегменту по числу заказов.

        Args:
            orders: Общее число заказов пользователя.

        Returns:
            Сегмент: ``1``, ``2``, ``3-4`` или ``5+``.
        """
        if orders == 1:
            return '1'
        if orders == 2:
            return '2'
        if orders <= 4:
            return '3-4'
        return '5+'

    def _phik_data(self) -> pd.DataFrame:
        """Подготовить данные для корреляционного анализа.

        Отбирает признаки ``PHIK_COLS`` и заполняет пропуски
        ``avg_days_between_orders`` значением -1: у одноразовых
        пользователей интервала нет. Значение -1 само отмечает
        сегмент «1 заказ», часть связи с ним получится
        механической — ограничение оговаривается в выводах.

        Returns:
            Таблица признаков для расчёта phi_k.
        """
        if 'first_order_dow' not in self.profile.columns:
            self.dow_retention()
        data = self.profile[self.PHIK_COLS].copy()
        data['avg_days_between_orders'] = (
            data['avg_days_between_orders'].fillna(-1)
        )
        return data

    def correlation_matrix(self) -> pd.DataFrame:
        """Рассчитать phi_k-корреляции признаков профиля (задача 4.4.1).

        Returns:
            Матрица phi_k признаков и total_orders.
        """
        data = self._phik_data()
        return data.phik_matrix(
            interval_cols=[
                'avg_revenue_rub',
                'avg_days_between_orders',
                'total_orders',
            ],
        )

    def correlation_matrix_segments(self) -> pd.DataFrame:
        """Рассчитать phi_k по сегментам числа заказов (задача 4.4.1).

        Одноразовые пользователи (38,7%) прижимают корреляции
        с непрерывным ``total_orders`` к нулю, поэтому основной
        анализ ведётся по сегментам 1 / 2 / 3-4 / 5+.

        Returns:
            Матрица phi_k признаков и сегментов числа заказов.
        """
        data = self._phik_data()
        data['orders_segment'] = (
            self.profile['total_orders'].apply(self._orders_segment)
        )
        seg_cols = [
            col for col in self.PHIK_COLS if col != 'total_orders'
        ] + ['orders_segment']
        return data[seg_cols].phik_matrix(
            interval_cols=[
                'avg_revenue_rub',
                'avg_days_between_orders',
            ],
        )
