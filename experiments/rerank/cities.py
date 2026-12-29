"""市の分け方。確認用の市の答えは、条件のファイル（config.json）ができるまで読めない。"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
GEOREF = os.path.join(HERE, '..', '..', 'pipelines', 'georef')
WORK = os.environ.get('WORK', '/home/user/work')
DEV = [*map(str, range(23101, 23117)), *map(str, range(26101, 26112)), '13215', '28210']
TEST = ['11222', '22211', '26209', '27228', '29201', '34207']
CONFIG = os.path.join(HERE, 'config.json')


def workdir(city, sheets):
    return os.path.join(WORK, f'{city}-s{sheets}')


def allow_truth(city):
    if city not in DEV and not os.path.exists(CONFIG):
        raise SystemExit(f'{city} は確認用の市です。config.json を書くまで答えを読めません')
