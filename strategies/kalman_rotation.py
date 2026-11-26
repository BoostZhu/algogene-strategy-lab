



from AlgoAPI import AlgoAPIUtil, AlgoAPI_Backtest
import math

class AlgoEvent:
    def __init__(self):
        self.instruments = ["SPY", "GLD"]

        # ---------- 交易参数 ----------
        self.warmup_bars = 20
        self.min_hold_bars = 10
        self.switch_margin = 0.5  # score difference >= 0.5 basis points / bar
        self.confirm_bars = 3
        self.switch_candidate = None
        self.switch_count = 0
        # ETF假设：volume=1代表1股。
        self.contract_multiplier = {
            "SPY": 1.0,
            "GLD": 1.0
        }

        # 用于买入预算的预计单边费用。
        # 请按平台实际费用修改；不是收益模型的一部分。
        self.fee_rate = 0.001

        # ---------- 卡尔曼参数 ----------
        # 输入为对数价格，下列均为方差参数。
        self.observation_variance = 1e-5
        self.level_process_variance = 1e-7
        self.slope_process_variance = 1e-9

        self.filters = {}

        # ---------- 行情与交易状态 ----------
        self.quote_cache = {}
        self.last_timestamp = None
        self.bar_count = 0

        self.holding_symbol = None
        self.entry_bar = None
        self.target_symbol = None

        self.phase = "idle"
        self.sell_bar = None

        self.first_bulk_logged = False
        self.last_log_date = None
        
        # 执行预算余量，不作为择时资产配置。
        self.execution_buffer = 0.05

        # 同一品种持续未成交时，逐步降低订单规模。
        self.buy_attempts = {}
        

    def start(self, mEvt):
        self.evt = AlgoAPI_Backtest.AlgoEvtHandler(
            self, mEvt
        )

        self.evt.consoleLog(
            "HOURLY KALMAN MATCHED ROTATION STARTED",
            "instruments:", self.instruments,
            "Set initial capital to 10000000 in UI."
        )

        self.evt.start()
    
    
     # 模型：二维局部线性趋势卡尔曼滤波
    # ==================================================

    def update_filter(self, symbol, price):
        observation = math.log(price)

        if symbol not in self.filters:
            self.filters[symbol] = {
                "level": observation,
                "slope": 0.0,
                "p00": 1e-4,
                "p01": 0.0,
                "p11": 1e-6
            }
            return

        state = self.filters[symbol]

        # 1. 状态预测
        level_pred = state["level"] + state["slope"]
        slope_pred = state["slope"]

        # 2. 协方差预测
        a = (
            state["p00"]
            + 2.0 * state["p01"]
            + state["p11"]
            + self.level_process_variance
        )
        b = state["p01"] + state["p11"]
        c = state["p11"] + self.slope_process_variance

        # 3. 创新与卡尔曼增益
        innovation = observation - level_pred
        innovation_variance = (
            a + self.observation_variance
        )

        gain_level = a / innovation_variance
        gain_slope = b / innovation_variance

        # 4. 更新状态估计
        state["level"] = (
            level_pred + gain_level * innovation
        )
        state["slope"] = (
            slope_pred + gain_slope * innovation
        )

        # 5. Joseph形式协方差更新
        one_minus_gain = 1.0 - gain_level
        r = self.observation_variance

        state["p00"] = max(
            1e-16,
            one_minus_gain ** 2 * a
            + gain_level ** 2 * r
        )

        state["p01"] = (
            one_minus_gain * (b - gain_slope * a)
            + gain_level * gain_slope * r
        )

        state["p11"] = max(
            1e-16,
            c
            - 2.0 * gain_slope * b
            + gain_slope ** 2 * a
            + gain_slope ** 2 * r
        )

    def model_scores(self):
        # 统一单位：每个观测周期的对数收益率（basis points）。
        # 与 momentum_baseline.py 中的简单平均动量直接可比。
        return {
            symbol: self.filters[symbol]["slope"] * 10000.0
            for symbol in self.instruments
        }

    # ==================================================
    # 小时行情入口
    # ==================================================

    def on_bulkdatafeed(self, isSync, bd, ab):
        if not self.first_bulk_logged:
            self.first_bulk_logged = True
            self.evt.consoleLog(
                "BULK RECEIVED:", list(bd.keys())
            )

        for symbol in self.instruments:
            if symbol in bd:
                self.quote_cache[symbol] = dict(bd[symbol])

        if any(
            s not in self.quote_cache
            for s in self.instruments
        ):
            return

        # 精确匹配时间戳，避免不同小时的行情混用。
        timestamps = [
            self.quote_cache[s].get("timestamp")
            for s in self.instruments
        ]

        if any(t is None for t in timestamps):
            return

        if len(set(timestamps)) != 1:
            return

        timestamp = timestamps[0]

        if (
            self.last_timestamp is not None
            and timestamp <= self.last_timestamp
        ):
            return

        prices = {}

        for symbol in self.instruments:
            try:
                price = float(
                    self.quote_cache[symbol]["lastPrice"]
                )
            except (KeyError, TypeError, ValueError):
                return

            if not math.isfinite(price) or price <= 0:
                return

            prices[symbol] = price

        previous_timestamp = self.last_timestamp

        if previous_timestamp is not None:
            gap_hours = (
                timestamp - previous_timestamp
            ).total_seconds() / 3600.0
        else:
            gap_hours = None

        # 输出前10根配对行情，核对真实频率。
        if self.bar_count < 10:
            self.evt.consoleLog(
                "BAR FREQUENCY CHECK:",
                "timestamp:", timestamp,
                "previous:", previous_timestamp,
                "gap hours:", gap_hours,
                "prices:", prices
            )

        self.last_timestamp = timestamp

        # 先交易：信号仅使用此前观测更新的模型。
        if self.bar_count >= self.warmup_bars:
            scores = self.model_scores()
            self.execute_rotation(
                timestamp, prices, scores, ab
            )

            if timestamp.date() != self.last_log_date:
                self.last_log_date = timestamp.date()
                self.evt.consoleLog(
                    "MODEL:",
                    timestamp,
                    "scores:", scores,
                    "holding:", self.holding_symbol,
                    "phase:", self.phase
                )

        # 后更新：本小时信息供下一小时使用。
        for symbol in self.instruments:
            self.update_filter(symbol, prices[symbol])

        self.bar_count += 1
        
        month = (timestamp.year, timestamp.month)

        if month != getattr(self, "_audit_month", None):
            self._audit_month = month

            self.evt.consoleLog(
                "MONTHLY AUDIT:",
                "timestamp:", timestamp,
                "processed bars:", self.bar_count,
                "NAV:", ab.get("NAV"),
                "available balance:", ab.get("availableBalance"),
                "holding:", self.holding_symbol,
                "phase:", self.phase
            )

        if self.bar_count in (1, 20, 60):
            self.evt.consoleLog(
                "WARMUP:", self.bar_count,
                "/", self.warmup_bars,
                timestamp
            )
        
        
     # 执行：查询实际持仓，先卖后买
    # ==================================================

    def execute_rotation(
        self, timestamp, prices, scores, ab
    ):
        positions, opened, pending = (
            self.evt.getSystemOrders()
        )

        if any(
            info.get("instrument") in self.instruments
            for info in pending.values()
        ):
            return

        held = []

        for symbol in self.instruments:
            quantity = float(
                positions.get(symbol, {}).get(
                    "netVolume", 0.0
                )
            )

            if quantity < -1e-8:
                self.evt.consoleLog(
                    "STOP: unexpected short position:",
                    symbol
                )
                return

            if quantity > 1e-8:
                held.append(symbol)

        # 只使用独立账户运行本策略。
        if len(held) > 1:
            self.evt.consoleLog(
                "STOP: multiple holdings detected.",
                held
            )
            return

        # 实际持仓是判断依据，不把发送订单视为成交。
        if held:
            actual_symbol = held[0]

            if actual_symbol != self.holding_symbol:
                self.holding_symbol = actual_symbol
                self.entry_bar = self.bar_count
        else:
            self.holding_symbol = None

        # 净仓为空但交易表仍有记录时，等待账户同步。
        open_records = [
            trade_id
            for trade_id, info in opened.items()
            if info.get("instrument") in self.instruments
        ]

        if not held and open_records:
            return

        winner = max(
            self.instruments,
            key=lambda s: scores[s]
        )

        # 卖出阶段：等旧仓实际消失。
        if self.phase == "selling":
            if held:
                # 每个新小时最多重试一次；
                # 存在未完成订单时已在函数开头返回。
                self.close_symbol(held[0], opened)
                return

            if self.bar_count <= self.sell_bar:
                return

            # 等待期间模型可能变化，按最新赢家买入。
            self.target_symbol = winner
            self.phase = "idle"

        if not held:
            self.open_symbol(winner, prices[winner], ab)
            return

        current = held[0]

        if winner == current:
            self.switch_candidate = None
            self.switch_count = 0
            return

        score_advantage = (
            scores[winner] - scores[current]
        )

        if score_advantage < self.switch_margin:
            self.switch_candidate = None
            self.switch_count = 0
            return

        # 连续观测中，必须是同一只候选资产领先。
        if self.switch_candidate == winner:
            self.switch_count += 1
        else:
            self.switch_candidate = winner
            self.switch_count = 1

        held_bars = (
            self.bar_count - self.entry_bar
            if self.entry_bar is not None
            else 0
        )

        if held_bars < self.min_hold_bars:
            return

        if self.switch_count < self.confirm_bars:
            return

        self.switch_candidate = None
        self.switch_count = 0

        submitted = self.close_symbol(current, opened)

        if submitted:
            self.target_symbol = winner
            self.phase = "selling"
            self.sell_bar = self.bar_count

            self.evt.consoleLog(
                "SWITCH:",
                timestamp,
                "from:", current,
                "to:", winner,
                "score advantage:", score_advantage
            )

    def close_symbol(self, symbol, opened):
        submitted = False

        for trade_id, info in list(opened.items()):
            if info.get("instrument") != symbol:
                continue

            order = AlgoAPIUtil.OrderObject(
                tradeID=trade_id,
                openclose="close"
            )

            self.evt.sendOrder(order)
            submitted = True

        return submitted

    def open_symbol(self, symbol, price, ab):
        available = float(ab.get("availableBalance", 0.0))
        nav = float(ab.get("NAV", 0.0))

        if (
            not math.isfinite(available)
            or not math.isfinite(nav)
            or available <= 0
            or nav <= 0
        ):
            self.evt.consoleLog(
                "INVALID BUY BUDGET:", ab
            )
            return

        # 满额投资目标，按整数股及预计费用计算。
        # NAV上限避免将保证金购买力当作自有资金。
        budget = min(available, nav)
        multiplier = self.contract_multiplier[symbol]

        quantity = math.floor(
            budget
            / (
                price
                * multiplier
                * (1.0 + self.fee_rate)
            )
        )

        if quantity < 1:
            self.evt.consoleLog(
                "INSUFFICIENT BUDGET:", symbol
            )
            return

        order = AlgoAPIUtil.OrderObject(
            instrument=symbol,
            openclose="open",
            buysell=1,
            ordertype=0,
            volume=float(quantity)
        )

        self.evt.sendOrder(order)

        self.evt.consoleLog(
            "BUY SUBMITTED:",
            symbol,
            "shares:", quantity,
            "signal bar:", self.bar_count
        )

    # ==================================================
    # 其他模板回调
    
    
    # def on_bulkdatafeed(self, isSync, bd, ab):
    #     pass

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



