"""Анализ лояльности пользователей Яндекс Афиши.

Запуск из корня проекта:
    python main.py
"""

import logging

from src.analysis import ProfileAnalyzer
from src.processing import DataProcessor

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(levelname)s  %(message)s',
    datefmt='%H:%M:%S',
)


def main() -> None:
    """Выполнить полный цикл: выгрузка, предобработка, анализ."""

    processor = DataProcessor()
    processor.load_data()
    processor.load_exchange_rates()
    processor.preprocess_data()

    analyzer = ProfileAnalyzer(processor.data)
    analyzer.create_profile()
    analyzer.filter_profile_outliers()

    print_report(analyzer)


def print_report(analyzer: ProfileAnalyzer) -> None:
    """Вывести итоговый отчёт в терминал (шаг 4 задания).

    Args:
        analyzer: Анализатор с построенным и очищенным профилем.
    """
    profile = analyzer.profile

    print('\n=== Отчёт: лояльность пользователей Яндекс Афиши ===')
    print(f'\nЗаказов в анализе: {len(analyzer.data)}, '
          f'пользователей: {len(profile)} (после фильтра аномалий)')

    print('\n--- Профиль ---')
    print(f'Доля вернувшихся (2+ заказа): {profile["is_two"].mean():.2%}')
    print(f'Медиана среднего интервала между заказами: '
          f'{profile["avg_days_between_orders"].median():.1f} дн.')

    print('\n--- Retention по типу первого мероприятия ---')
    print(analyzer.retention_by_segment('first_event_type').round(3))

    print('\n--- Retention по устройству первого заказа ---')
    print(analyzer.retention_by_segment('first_device_type').round(3))

    print('\n--- Retention по региону первого заказа (топ-10) ---')
    print(analyzer.retention_by_segment('first_region', top=10).round(3))

    print('\n--- Проверка гипотез ---')
    h1 = analyzer.check_event_hypothesis()
    verdict1 = (
        'ОПРОВЕРГНУТА: начавшие со спорта возвращаются реже'
        if h1['sport_returned'] < h1['concert_returned']
        else 'подтверждена'
    )
    print(f'Гипотеза 1 (спорт чаще концертов) — {verdict1}')

    h2 = analyzer.check_region_hypothesis()
    verdict2 = (
        'ПОДТВЕРЖДЕНА: в активных регионах возврат выше'
        if h2['top_users_share'] > h2['rest_users_share']
        else 'опровергнута'
    )
    print(f'Гипотеза 2 (активные регионы удерживают лучше) — {verdict2}')

    print('\n--- Средняя выручка с заказа (avg_revenue_rub) ---')
    print(analyzer.revenue_by_returning())

    print('\n--- День недели первого заказа ---')
    print(analyzer.dow_retention().round(3))

    print('\n--- Корреляции phi_k ---')
    overall = analyzer.correlation_matrix().round(2)
    print('С непрерывным total_orders (низкие из-за 38,7% '
          'одноразовых пользователей):')
    print(overall['total_orders'].sort_values(ascending=False).head(3))

    segments = analyzer.correlation_matrix_segments().round(2)
    print('\nС сегментами числа заказов (1 / 2 / 3-4 / 5+):')
    print(segments['orders_segment'].sort_values(ascending=False).head(3))
    print(f"\nfirst_region и first_event_type связаны между собой: "
          f"{segments.loc['first_region', 'first_event_type']}")


if __name__ == '__main__':
    main()
