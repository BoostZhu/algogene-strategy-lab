"""Alternative: Kalman relative-strength rotation with ATR entry sizing.
Stay in cash when both prior-observation slopes are nonpositive, after the
minimum holding period. 90% entry cap; 0.5% NAV / 2 ATR sizing proxy; no stops.
This has a different exposure/risk profile from the conservative Hybrid.
"""
from AlgoAPI import AlgoAPIUtil, AlgoAPI_Backtest
import math

class ResearchBase:

    def __init__(self):
        self.instruments = ['SPY', 'GLD']
        self.warmup_bars = 20
        self.min_hold_bars = 10
        self.switch_margin = 0.5
        self.confirm_bars = 3
        self.switch_candidate = None
        self.switch_count = 0
        self.contract_multiplier = {'SPY': 1.0, 'GLD': 1.0}
        self.fee_rate = 0.001
        self.observation_variance = 1e-05
        self.level_process_variance = 1e-07
        self.slope_process_variance = 1e-09
        self.filters = {}
        self.quote_cache = {}
        self.last_timestamp = None
        self.bar_count = 0
        self.holding_symbol = None
        self.entry_bar = None
        self.target_symbol = None
        self.phase = 'idle'
        self.sell_bar = None
        self.first_bulk_logged = False
        self.last_log_date = None
        self.execution_buffer = 0.05
        self.buy_attempts = {}

    def start(self, mEvt):
        self.evt = AlgoAPI_Backtest.AlgoEvtHandler(self, mEvt)
        self.evt.consoleLog('KALMAN ATR CASH ROTATION STARTED', 'instruments:', self.instruments, 'Use shared backtest protocol in UI.')
        self.evt.start()

    def update_filter(self, symbol, price):
        observation = math.log(price)
        if symbol not in self.filters:
            self.filters[symbol] = {'level': observation, 'slope': 0.0, 'p00': 0.0001, 'p01': 0.0, 'p11': 1e-06}
            return
        state = self.filters[symbol]
        level_pred = state['level'] + state['slope']
        slope_pred = state['slope']
        a = state['p00'] + 2.0 * state['p01'] + state['p11'] + self.level_process_variance
        b = state['p01'] + state['p11']
        c = state['p11'] + self.slope_process_variance
        innovation = observation - level_pred
        innovation_variance = a + self.observation_variance
        gain_level = a / innovation_variance
        gain_slope = b / innovation_variance
        state['level'] = level_pred + gain_level * innovation
        state['slope'] = slope_pred + gain_slope * innovation
        one_minus_gain = 1.0 - gain_level
        r = self.observation_variance
        state['p00'] = max(1e-16, one_minus_gain ** 2 * a + gain_level ** 2 * r)
        state['p01'] = one_minus_gain * (b - gain_slope * a) + gain_level * gain_slope * r
        state['p11'] = max(1e-16, c - 2.0 * gain_slope * b + gain_slope ** 2 * a + gain_slope ** 2 * r)

    def model_scores(self):
        return {symbol: self.filters[symbol]['slope'] * 10000.0 for symbol in self.instruments}

    def on_bulkdatafeed(self, isSync, bd, ab):
        if not self.first_bulk_logged:
            self.first_bulk_logged = True
            self.evt.consoleLog('BULK RECEIVED:', list(bd.keys()))
        for symbol in self.instruments:
            if symbol in bd:
                self.quote_cache[symbol] = dict(bd[symbol])
        if any((s not in self.quote_cache for s in self.instruments)):
            return
        timestamps = [self.quote_cache[s].get('timestamp') for s in self.instruments]
        if any((t is None for t in timestamps)):
            return
        if len(set(timestamps)) != 1:
            return
        timestamp = timestamps[0]
        if self.last_timestamp is not None and timestamp <= self.last_timestamp:
            return
        prices = {}
        for symbol in self.instruments:
            try:
                price = float(self.quote_cache[symbol]['lastPrice'])
            except (KeyError, TypeError, ValueError):
                return
            if not math.isfinite(price) or price <= 0:
                return
            prices[symbol] = price
        previous_timestamp = self.last_timestamp
        if previous_timestamp is not None:
            gap_hours = (timestamp - previous_timestamp).total_seconds() / 3600.0
        else:
            gap_hours = None
        if self.bar_count < 10:
            self.evt.consoleLog('BAR FREQUENCY CHECK:', 'timestamp:', timestamp, 'previous:', previous_timestamp, 'gap hours:', gap_hours, 'prices:', prices)
        self.last_timestamp = timestamp
        if self.bar_count >= self.warmup_bars:
            scores = self.model_scores()
            self.execute_rotation(timestamp, prices, scores, ab)
            if timestamp.date() != self.last_log_date:
                self.last_log_date = timestamp.date()
                self.evt.consoleLog('MODEL:', timestamp, 'scores:', scores, 'holding:', self.holding_symbol, 'phase:', self.phase)
        for symbol in self.instruments:
            self.update_filter(symbol, prices[symbol])
        self.bar_count += 1
        month = (timestamp.year, timestamp.month)
        if month != getattr(self, '_audit_month', None):
            self._audit_month = month
            self.evt.consoleLog('MONTHLY AUDIT:', 'timestamp:', timestamp, 'processed bars:', self.bar_count, 'NAV:', ab.get('NAV'), 'available balance:', ab.get('availableBalance'), 'holding:', self.holding_symbol, 'phase:', self.phase)
        if self.bar_count in (1, 20, 60):
            self.evt.consoleLog('WARMUP:', self.bar_count, '/', self.warmup_bars, timestamp)

    def execute_rotation(self, timestamp, prices, scores, ab):
        (positions, opened, pending) = self.evt.getSystemOrders()
        if any((info.get('instrument') in self.instruments for info in pending.values())):
            return
        held = []
        for symbol in self.instruments:
            quantity = float(positions.get(symbol, {}).get('netVolume', 0.0))
            if quantity < -1e-08:
                self.evt.consoleLog('STOP: unexpected short position:', symbol)
                return
            if quantity > 1e-08:
                held.append(symbol)
        if len(held) > 1:
            self.evt.consoleLog('STOP: multiple holdings detected.', held)
            return
        if held:
            actual_symbol = held[0]
            if actual_symbol != self.holding_symbol:
                self.holding_symbol = actual_symbol
                self.entry_bar = self.bar_count
        else:
            self.holding_symbol = None
        open_records = [trade_id for (trade_id, info) in opened.items() if info.get('instrument') in self.instruments]
        if not held and open_records:
            return
        winner = max(self.instruments, key=lambda s: scores[s])
        if self.cash_filter and scores[winner] <= 0:
            self.switch_candidate = None
            self.switch_count = 0
            if held and self.bar_count - self.entry_bar >= self.min_hold_bars:
                if self.close_symbol(held[0], opened):
                    self.phase = 'selling'
                    self.sell_bar = self.bar_count
            return
        if self.phase == 'selling':
            if held:
                self.close_symbol(held[0], opened)
                return
            if self.bar_count <= self.sell_bar:
                return
            self.target_symbol = winner
            self.phase = 'idle'
        if not held:
            self.open_symbol(winner, prices[winner], ab)
            return
        current = held[0]
        if winner == current:
            self.switch_candidate = None
            self.switch_count = 0
            return
        score_advantage = scores[winner] - scores[current]
        if score_advantage < self.switch_margin:
            self.switch_candidate = None
            self.switch_count = 0
            return
        if self.switch_candidate == winner:
            self.switch_count += 1
        else:
            self.switch_candidate = winner
            self.switch_count = 1
        held_bars = self.bar_count - self.entry_bar if self.entry_bar is not None else 0
        if held_bars < self.min_hold_bars:
            return
        if self.switch_count < self.confirm_bars:
            return
        self.switch_candidate = None
        self.switch_count = 0
        submitted = self.close_symbol(current, opened)
        if submitted:
            self.target_symbol = winner
            self.phase = 'selling'
            self.sell_bar = self.bar_count
            self.evt.consoleLog('SWITCH:', timestamp, 'from:', current, 'to:', winner, 'score advantage:', score_advantage)

    def close_symbol(self, symbol, opened):
        submitted = False
        for (trade_id, info) in list(opened.items()):
            if info.get('instrument') != symbol:
                continue
            order = AlgoAPIUtil.OrderObject(tradeID=trade_id, openclose='close')
            self.evt.sendOrder(order)
            submitted = True
        return submitted

    def open_symbol(self, symbol, price, ab):
        available = float(ab.get('availableBalance', 0.0))
        nav = float(ab.get('NAV', 0.0))
        if not math.isfinite(available) or not math.isfinite(nav) or available <= 0 or (nav <= 0):
            self.evt.consoleLog('INVALID BUY BUDGET:', ab)
            return
        budget = min(available, nav * self.research_allocation)
        if self.atr_risk is not None:
            history = self.evt.getHistoricalBar({'instrument': symbol}, 16, 'D')
            if not history or len(history) < 15:
                return
            bars = [history[k] for k in sorted(history)]
            tr = [max(float(bars[i]['h']) - float(bars[i]['l']), abs(float(bars[i]['h']) - float(bars[i - 1]['c'])), abs(float(bars[i]['l']) - float(bars[i - 1]['c']))) for i in range(1, len(bars))]
            atr = sum(tr[-14:]) / 14.0
            if not math.isfinite(atr) or atr <= 0:
                return
            budget = min(budget, nav * self.atr_risk / (2.0 * atr) * price)
        multiplier = self.contract_multiplier[symbol]
        quantity = math.floor(budget / (price * multiplier * (1.0 + self.fee_rate)))
        if quantity < 1:
            self.evt.consoleLog('INSUFFICIENT BUDGET:', symbol)
            return
        order = AlgoAPIUtil.OrderObject(instrument=symbol, openclose='open', buysell=1, ordertype=0, volume=float(quantity))
        self.evt.sendOrder(order)
        self.evt.consoleLog('BUY SUBMITTED:', symbol, 'shares:', quantity, 'signal bar:', self.bar_count)

    def on_marketdatafeed(self, md, ab):
        pass

    def on_newsdatafeed(self, nd):
        pass

    def on_weatherdatafeed(self, wd):
        pass

    def on_econsdatafeed(self, ed):
        pass

    def on_corpAnnouncement(self, ca):
        pass

    def on_orderfeed(self, of):
        pass

    def on_dailyPLfeed(self, pl):
        pass

    def on_openPositionfeed(self, op, oo, uo):
        pass

class AlgoEvent(ResearchBase):

    def __init__(self):
        super().__init__()
        self.variant_name = 'R4_atr_cash'
        self.research_allocation = 0.9
        self.atr_risk = 0.005
        self.cash_filter = True
        self.audit_n = 0
        self.audit_exposure_sum = 0.0
        self.audit_exposure_max = 0.0
        self.audit_cash_bars = 0
        self.audit_month = None
        self.audit_held = set()
        self.audit_close_intents = {}
        self.audit_exits = {}

    def on_bulkdatafeed(self, isSync, bd, ab):
        before = self.last_timestamp
        super().on_bulkdatafeed(isSync, bd, ab)
        ts = self.last_timestamp
        if ts is None or ts == before:
            return
        (positions, opened, pending) = self.evt.getSystemOrders()
        nav = float(ab.get('NAV', 0))
        exposure = 0.0
        held = set()
        for symbol in self.instruments:
            q = float(positions.get(symbol, {}).get('netVolume', 0))
            quote = bd.get(symbol, self.quote_cache.get(symbol, {}))
            p = float(quote.get('lastPrice', 0))
            exposure += abs(q * p * self.contract_multiplier[symbol])
            if abs(q) > 1e-08:
                held.add(symbol)
        for symbol in self.audit_held - held:
            reason = self.audit_close_intents.pop(symbol, 'unattributed_position_exit')
            self.audit_exits[reason] = self.audit_exits.get(reason, 0) + 1
        self.audit_held = held
        self.audit_n += 1
        fraction = exposure / nav if nav > 0 else 0.0
        self.audit_exposure_sum += fraction
        self.audit_exposure_max = max(self.audit_exposure_max, fraction)
        self.audit_cash_bars += int(not held)
        month = (ts.year, ts.month)
        if month != self.audit_month or (ts.month == 12 and ts.day >= 30):
            self.audit_month = month
            self.evt.consoleLog('RESEARCH_AUDIT', self.variant_name, str(ts), 'bars', self.audit_n, 'mean_exposure', self.audit_exposure_sum / self.audit_n, 'max_exposure', self.audit_exposure_max, 'cash_bar_fraction', self.audit_cash_bars / self.audit_n, 'exits', self.audit_exits, 'NAV', nav)

    def close_symbol(self, symbol, opened):
        result = super().close_symbol(symbol, opened)
        if result:
            self.audit_close_intents[symbol] = 'signal_exit'
        return result
