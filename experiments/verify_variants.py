"""Deterministic behavioral checks; synthetic prices are not performance evidence."""
import datetime as dt
import importlib.util
import math
from pathlib import Path
import sys
import types
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
class Order:
    def __init__(self, **kw): self.__dict__.update(kw)
sys.modules['AlgoAPI'] = types.SimpleNamespace(AlgoAPIUtil=types.SimpleNamespace(OrderObject=Order), AlgoAPI_Backtest=None)

def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.AlgoEvent()

class Event:
    def __init__(self):
        self.positions = {}
        self.opened = {}
        self.orders = []
        self.updates = []
        self.counter = 0
        self.history = {}
    def consoleLog(self, *args): pass
    def getSystemOrders(self): return self.positions, self.opened, {}
    def getHistoricalBar(self, *args): return self.history
    def sendOrder(self, order):
        self.orders.append(vars(order).copy())
        if order.openclose == 'open':
            self.counter += 1
            self.positions[order.instrument] = {'netVolume': order.volume}
            self.opened[str(self.counter)] = vars(order).copy()
        else:
            record = self.opened.pop(order.tradeID)
            self.positions.pop(record['instrument'], None)
    def update_opened_order(self, **kw): self.updates.append(kw)

class Checks(unittest.TestCase):
    def test_original_behavior_parity(self):
        for original, variant in [('strategies/hybrid_original.py','H0_original'), ('strategies/kalman_rotation.py','R0_original')]:
            a = load(ROOT/original)
            b = load(HERE/'variants'/f'{variant}.py')
            a.evt, b.evt = Event(), Event()
            for n in range(200):
                ts = dt.datetime(2021,1,1) + dt.timedelta(days=n)
                bd = {s: {'timestamp':ts,'lastPrice':100*math.exp(0.03*math.sin(n/13+j)+n*.0005)} for j,s in enumerate(a.instruments)}
                # Fixed feature panel avoids expensive GARCH fits in this behavioral check.
                if variant.startswith('H'):
                    features = {s:dict(adx=15 if n%40<20 else 30, rsi=35+n%40, sma100=100,close=103,atr=2,garch_sigma=.01) for s in a.instruments}
                    for algo in (a,b):
                        algo.daily_feature_cache = features
                        algo.last_feature_date = ts.date()
                ab = dict(NAV=1e8,availableBalance=1e8)
                a.on_bulkdatafeed(True,bd,ab)
                b.on_bulkdatafeed(True,bd,ab)
                self.assertEqual(a.evt.orders,b.evt.orders)
                self.assertEqual(a.evt.updates,b.evt.updates)
            self.assertGreater(len(a.evt.orders), 1)
    def test_rsi_ablation(self):
        a,b = [load(HERE/'variants'/f'{v}.py') for v in ['H0_original','H1_no_rsi']]
        for algo in (a,b):
            algo.filters = {s:dict(slope=.002,p11=1e-6) for s in algo.instruments}
            algo.daily_feature_cache = {s:dict(adx=15,rsi=50) for s in algo.instruments}
        self.assertAlmostEqual(a.model_scores()['SPY'],1)
        self.assertAlmostEqual(b.model_scores()['SPY'],2)
    def test_hysteresis_and_stop(self):
        for variant, should_close in [('H0_original',True),('H2_hysteresis',False)]:
            algo = load(HERE/'variants'/f'{variant}.py'); algo.evt = Event()
            algo.evt.positions={'SPY':dict(netVolume=100)}
            algo.evt.opened={'1':dict(instrument='SPY',stopLossLevel=90)}
            algo.entry_bars={'SPY':0}; algo.bar_count=20
            for _ in range(2):
                algo.execute_portfolio(None,dict(SPY=100,GLD=100),dict(SPY=1,GLD=0),dict(NAV=1e8,availableBalance=1e8))
            self.assertEqual(bool(algo.evt.orders),should_close)
        algo=load(HERE/'variants/H3_no_stop.py'); algo.evt=Event()
        algo.daily_feature_cache={'SPY':dict(atr=2,garch_sigma=.01)}
        algo.open_symbol('SPY',100,dict(NAV=1e8,availableBalance=1e8),0)
        self.assertIsNone(algo.evt.orders[0]['stopLossLevel'])
        algo.manage_trailing_stop('SPY',110,algo.evt.opened)
        self.assertEqual(algo.evt.updates,[])
    def test_risk_quantity_and_allocation(self):
        algo=load(HERE/'variants/H0_original.py'); algo.evt=Event()
        algo.daily_feature_cache={'SPY':dict(atr=2,garch_sigma=.01)}
        exposure=algo.open_symbol('SPY',100,dict(NAV=1e8,availableBalance=1e8),0)
        self.assertEqual(exposure,6250000)
        algo=load(HERE/'variants/R1_low_exposure.py'); algo.evt=Event()
        algo.open_symbol('SPY',100,dict(NAV=1e8,availableBalance=1e8))
        self.assertLessEqual(algo.evt.orders[0]['volume']*100*1.001,1.5e7)
    def test_final_export_behavior(self):
        a=load(HERE/'variants/H6_pure_no_stop.py')
        b=load(ROOT/'strategies/hybrid_improved.py')
        for algo in (a,b):
            algo.evt=Event()
            algo.evt.history={i:dict(c=100+i*.1+math.sin(i/6),h=102+i*.1+math.sin(i/6),l=98+i*.1+math.sin(i/6)) for i in range(253)}
            algo.forecast_garch_volatility=lambda closes: .01
        for n in range(150):
            ts=dt.datetime(2021,1,1)+dt.timedelta(days=n)
            bd={symbol:dict(timestamp=ts,lastPrice=100*math.exp(.03*math.sin(n/13+j)+n*.0005)) for j,symbol in enumerate(a.instruments)}
            for algo in (a,b):algo.on_bulkdatafeed(True,bd,dict(NAV=1e8,availableBalance=1e8))
            self.assertEqual(a.evt.orders,b.evt.orders)
            if n>=20:self.assertEqual(a.model_scores(),b.model_scores())
            for symbol in a.instruments:
                self.assertEqual(a.daily_feature_cache[symbol]['atr'],b.daily_feature_cache[symbol]['atr'])
                self.assertEqual(a.daily_feature_cache[symbol]['garch_sigma'],b.daily_feature_cache[symbol]['garch_sigma'])
        self.assertGreater(len(a.evt.orders),1)

    def test_combined_cash_exit_holding_period(self):
        algo=load(HERE/'variants/R4_atr_cash.py');algo.evt=Event()
        algo.evt.positions={'SPY':dict(netVolume=100)}
        algo.evt.opened={'1':dict(instrument='SPY')}
        algo.holding_symbol='SPY';algo.entry_bar=0;algo.bar_count=5
        args=(None,dict(SPY=100,GLD=100),dict(SPY=-1,GLD=-2),dict(NAV=1e8,availableBalance=1e8))
        algo.execute_rotation(*args)
        self.assertEqual(algo.evt.orders,[])
        algo.bar_count=10;algo.execute_rotation(*args)
        self.assertEqual(algo.evt.orders[0]['openclose'],'close')
        self.assertEqual(algo.phase,'selling')

    def test_cash_filter(self):
        algo=load(HERE/'variants/R3_cash_filter.py'); algo.evt=Event()
        algo.execute_rotation(None,dict(SPY=100,GLD=100),dict(SPY=-1,GLD=-2),dict(NAV=1e8,availableBalance=1e8))
        self.assertEqual(algo.evt.orders,[])

if __name__ == '__main__': unittest.main(verbosity=2)
