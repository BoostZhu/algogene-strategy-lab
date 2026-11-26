
from AlgoAPI import AlgoAPIUtil, AlgoAPI_Backtest
import math


class AlgoEvent:
    def __init__(self):
        self.instruments = ["SPY","GLD"]

        self.warmup_bars = 20
        self.min_hold_bars = 10
        self.confirm_bars = 2
        # The model gates entries/exits; target weights size entries.
        # This version does not force periodic weight rebalancing.
        self.entry_score_threshold = 1.5
        # Weights are shares of the total allocation cap: 50/50 of 90% NAV.
        self.target_weights = {
            "SPY": 0.3,
            "GLD": 0.7
        }
        self.max_total_allocation = 0.90
        self.max_symbol_allocation = 0.55
        self.slippage_buffer_rate = 0.0005

        self.observation_variance = 1e-5
        self.level_process_variance = 1e-7
        self.slope_process_variance = 1e-9

        self.contract_multiplier = {
            "SPY": 1.0,
            "GLD": 1.0
        }
        self.fee_rate = 0.001

        self.trend_adx_threshold = 25.0
        self.range_adx_threshold = 20.0
        self.atr_period = 14
        self.atr_multiple = 2.0
        self.rsi_period = 14
        self.rsi_entry_threshold = 30.0

        self.garch_return_periods = 120
        self.garch_min_returns = 120
        self.garch_stop_multiple = 2.5
        self.risk_fraction_per_symbol = 0.0025

        self.filters = {}
        self.quote_cache = {}
        self.last_timestamp = None
        self.bar_count = 0

        self.held_symbols = []
        self.entry_bars = {}
        self.signal_states = {}
        self.signal_counts = {}
        self.last_log_date = None
        self.daily_feature_cache = {}
        self.last_feature_date = None
        self.buy_attempts = {}
        self.peak_nav = None
        self.current_drawdown = 0.0
        self.max_drawdown = 0.0

    def start(self, mEvt):
        subscribed = mEvt.get("subscribeList", [])
        if set(subscribed) != set(self.instruments):
            raise ValueError(
                "Subscribe exactly to SPY and GLD for this strategy."
            )

        self.evt = AlgoAPI_Backtest.AlgoEvtHandler(self, mEvt)
        self.evt.consoleLog(
            "HYBRID ADAPTIVE KALMAN PORTFOLIO STARTED",
            "instruments:", self.instruments,
            "target weights:", self.target_weights,
            "max total allocation:", self.max_total_allocation,
            "max symbol allocation:", self.max_symbol_allocation,
            "slippage budget buffer:", self.slippage_buffer_rate,
        )
        self.evt.start()

    # Two-dimensional local linear Kalman trend filter.
    def update_filter(self, symbol, price):
        observation = math.log(price)

        if symbol not in self.filters:
            self.filters[symbol] = {
                "level": observation,
                "slope": 0.0,
                "p00": 1e-4,
                "p01": 0.0,
                "p11": 1e-6,
            }
            return

        state = self.filters[symbol]
        level_pred = state["level"] + state["slope"]
        slope_pred = state["slope"]

        a = (
            state["p00"]
            + 2.0 * state["p01"]
            + state["p11"]
            + self.level_process_variance
        )
        b = state["p01"] + state["p11"]
        c = state["p11"] + self.slope_process_variance

        innovation = observation - level_pred
        innovation_variance = a + self.observation_variance
        gain_level = a / innovation_variance
        gain_slope = b / innovation_variance

        state["level"] = level_pred + gain_level * innovation
        state["slope"] = slope_pred + gain_slope * innovation

        one_minus_gain = 1.0 - gain_level
        r = self.observation_variance
        state["p00"] = max(
            1e-16,
            one_minus_gain ** 2 * a + gain_level ** 2 * r,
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
            + gain_slope ** 2 * r,
        )

    def model_scores(self):
        scores = {}
        for symbol in self.instruments:
            state = self.filters[symbol]
            slope = state["slope"]
            variance = max(state["p11"], 1e-16)
            kalman_score = slope / math.sqrt(variance)

            features = self.daily_feature_cache.get(symbol, {})
            adx = features.get("adx")
            rsi = features.get("rsi")
            sma100 = features.get("sma100")
            close = features.get("close")

            if adx is not None and rsi is not None:
                if adx >= self.trend_adx_threshold:
                    trend_bonus = 0.0
                    if sma100 is not None and close is not None:
                        trend_bonus = max(
                            -1.0,
                            min(1.0, (close / sma100 - 1.0) * 20.0),
                        )
                    if slope > 0:
                        kalman_score += 0.5 + trend_bonus
                    else:
                        kalman_score -= 1.0
                elif adx < self.range_adx_threshold:
                    mean_reversion_bonus = (
                        self.rsi_entry_threshold - rsi
                    ) / 20.0
                    kalman_score += mean_reversion_bonus
                    if rsi >= 70.0:
                        kalman_score -= 1.0

            scores[symbol] = kalman_score
        return scores

    def on_bulkdatafeed(self, isSync, bd, ab):
        if any(symbol not in bd for symbol in self.instruments):
            return

        timestamps = [
            bd[symbol].get("timestamp")
            for symbol in self.instruments
        ]
        if any(timestamp is None for timestamp in timestamps):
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
                price = float(bd[symbol]["lastPrice"])
            except (KeyError, TypeError, ValueError):
                return
            if not math.isfinite(price) or price <= 0:
                return
            prices[symbol] = price

        self.last_timestamp = timestamp
        self.update_drawdown(ab)
        self.update_daily_features(timestamp)

        if self.bar_count >= self.warmup_bars:
            scores = self.model_scores()
            self.execute_portfolio(timestamp, prices, scores, ab)
        else:
            scores = None

        for symbol in self.instruments:
            self.update_filter(symbol, prices[symbol])

        if timestamp.date() != self.last_log_date:
            self.last_log_date = timestamp.date()
            self.evt.consoleLog(
                "HYBRID MODEL:",
                timestamp,
                "scores:", scores,
                "holdings:", self.held_symbols,
                "current drawdown:", self.current_drawdown,
                "max drawdown:", self.max_drawdown,
                "features:", self.daily_feature_cache,
            )

        self.bar_count += 1

    def update_drawdown(self, ab):
        nav = float(ab.get("NAV", 0.0))
        if not math.isfinite(nav) or nav <= 0:
            return
        if self.peak_nav is None or nav > self.peak_nav:
            self.peak_nav = nav
        self.current_drawdown = (
            self.peak_nav - nav
        ) / self.peak_nav
        self.max_drawdown = max(
            self.max_drawdown,
            self.current_drawdown,
        )

    def update_daily_features(self, timestamp):
        feature_date = timestamp.date()
        if feature_date == self.last_feature_date:
            return

        self.last_feature_date = feature_date
        lookback = max(253, self.garch_return_periods + 1)
        for symbol in self.instruments:
            historical = self.evt.getHistoricalBar(
                {"instrument": symbol},
                lookback,
                "D",
            )
            if not historical:
                continue

            bars = [historical[key] for key in sorted(historical)]
            try:
                closes = [float(bar["c"]) for bar in bars]
                highs = [float(bar["h"]) for bar in bars]
                lows = [float(bar["l"]) for bar in bars]
            except (KeyError, TypeError, ValueError):
                continue

            if len(closes) < 101:
                continue
            if any(
                not math.isfinite(value)
                for values in (closes, highs, lows)
                for value in values
            ):
                continue

            true_ranges = []
            for index in range(1, len(closes)):
                true_ranges.append(
                    max(
                        highs[index] - lows[index],
                        abs(highs[index] - closes[index - 1]),
                        abs(lows[index] - closes[index - 1]),
                    )
                )
            atr = (
                sum(true_ranges[-self.atr_period:])
                / self.atr_period
                if len(true_ranges) >= self.atr_period
                else None
            )
            adx = self.calculate_adx(
                highs, lows, closes, self.atr_period
            )
            rsi = self.calculate_rsi(closes, self.rsi_period)
            garch = self.forecast_garch_volatility(closes)

            self.daily_feature_cache[symbol] = {
                "close": closes[-1],
                "sma100": sum(closes[-100:]) / 100.0,
                "atr": atr,
                "adx": adx,
                "rsi": rsi,
                "garch_sigma": garch,
            }

    def calculate_rsi(self, closes, period):
        if len(closes) <= period:
            return None
        changes = [
            closes[index] - closes[index - 1]
            for index in range(1, len(closes))
        ]
        gains = [max(change, 0.0) for change in changes]
        losses = [max(-change, 0.0) for change in changes]

        average_gain = sum(gains[:period]) / period
        average_loss = sum(losses[:period]) / period
        for index in range(period, len(changes)):
            average_gain = (
                average_gain * (period - 1) + gains[index]
            ) / period
            average_loss = (
                average_loss * (period - 1) + losses[index]
            ) / period

        if average_gain == 0 and average_loss == 0:
            return 50.0
        if average_loss == 0:
            return 100.0
        relative_strength = average_gain / average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)

    def calculate_adx(self, highs, lows, closes, period):
        if len(closes) < 2 * period + 1:
            return None

        true_ranges = []
        positive_dm = []
        negative_dm = []
        for index in range(1, len(closes)):
            upward_move = highs[index] - highs[index - 1]
            downward_move = lows[index - 1] - lows[index]
            true_ranges.append(
                max(
                    highs[index] - lows[index],
                    abs(highs[index] - closes[index - 1]),
                    abs(lows[index] - closes[index - 1]),
                )
            )
            positive_dm.append(
                upward_move
                if upward_move > downward_move and upward_move > 0
                else 0.0
            )
            negative_dm.append(
                downward_move
                if downward_move > upward_move and downward_move > 0
                else 0.0
            )

        smoothed_tr = sum(true_ranges[:period])
        smoothed_positive_dm = sum(positive_dm[:period])
        smoothed_negative_dm = sum(negative_dm[:period])
        dx_values = []

        for index in range(period - 1, len(true_ranges)):
            if index >= period:
                smoothed_tr += (
                    true_ranges[index] - smoothed_tr / period
                )
                smoothed_positive_dm += (
                    positive_dm[index]
                    - smoothed_positive_dm / period
                )
                smoothed_negative_dm += (
                    negative_dm[index]
                    - smoothed_negative_dm / period
                )

            if smoothed_tr <= 0:
                dx_values.append(0.0)
                continue
            positive_di = 100.0 * smoothed_positive_dm / smoothed_tr
            negative_di = 100.0 * smoothed_negative_dm / smoothed_tr
            di_sum = positive_di + negative_di
            dx_values.append(
                100.0 * abs(positive_di - negative_di) / di_sum
                if di_sum > 0
                else 0.0
            )

        if len(dx_values) < period:
            return None
        adx = sum(dx_values[:period]) / period
        for dx_value in dx_values[period:]:
            adx = (
                adx * (period - 1) + dx_value
            ) / period
        return adx

    def forecast_garch_volatility(self, closes):
        returns = [
            100.0 * (
                math.log(closes[index])
                - math.log(closes[index - 1])
            )
            for index in range(1, len(closes))
        ]
        returns = returns[-self.garch_return_periods:]
        if (
            len(returns) < self.garch_min_returns
            or any(not math.isfinite(value) for value in returns)
        ):
            return None

        mean_return = sum(returns) / len(returns)
        residuals = [value - mean_return for value in returns]
        long_run_variance = sum(
            value * value for value in residuals
        ) / (len(residuals) - 1)
        if (
            not math.isfinite(long_run_variance)
            or long_run_variance <= 1e-12
        ):
            return None

        best_score = math.inf
        best_alpha = None
        best_beta = None
        best_variance = None
        for alpha_percent in range(2, 31, 2):
            alpha = alpha_percent / 100.0
            for beta_percent in range(50, 100, 2):
                beta = beta_percent / 100.0
                if alpha + beta >= 0.995:
                    continue
                result = self.garch_likelihood(
                    residuals,
                    long_run_variance,
                    alpha,
                    beta,
                )
                if result is not None and result[0] < best_score:
                    best_score = result[0]
                    best_alpha = alpha
                    best_beta = beta
                    best_variance = result[1]

        if best_alpha is None or best_beta is None:
            return None

        alpha_center = int(round(best_alpha * 100))
        beta_center = int(round(best_beta * 100))
        for alpha_percent in range(
            max(1, alpha_center - 3),
            min(40, alpha_center + 3) + 1,
        ):
            alpha = alpha_percent / 100.0
            for beta_percent in range(
                max(1, beta_center - 3),
                min(99, beta_center + 3) + 1,
            ):
                beta = beta_percent / 100.0
                if alpha + beta >= 0.995:
                    continue
                result = self.garch_likelihood(
                    residuals,
                    long_run_variance,
                    alpha,
                    beta,
                )
                if result is not None and result[0] < best_score:
                    best_score = result[0]
                    best_alpha = alpha
                    best_beta = beta
                    best_variance = result[1]

        forecast_sigma = math.sqrt(best_variance) / 100.0
        if (
            not math.isfinite(forecast_sigma)
            or forecast_sigma <= 0
        ):
            return None
        return forecast_sigma

    def garch_likelihood(
        self, residuals, long_run_variance, alpha, beta
    ):
        omega = (1.0 - alpha - beta) * long_run_variance
        variance = long_run_variance
        negative_log_likelihood = 0.0
        for residual in residuals:
            if (
                not math.isfinite(variance)
                or variance <= 1e-12
            ):
                return None
            negative_log_likelihood += (
                math.log(variance)
                + residual * residual / variance
            )
            variance = (
                omega
                + alpha * residual * residual
                + beta * variance
            )
        if (
            not math.isfinite(negative_log_likelihood)
            or not math.isfinite(variance)
            or variance <= 0
        ):
            return None
        return negative_log_likelihood, variance

    def execute_portfolio(self, timestamp, prices, scores, ab):
        positions, opened, pending = (
            self.evt.getSystemOrders()
        )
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
                    symbol,
                )
                return
            if quantity > 1e-8:
                held.append(symbol)

        self.held_symbols = held
        for symbol in held:
            if symbol not in self.entry_bars:
                self.entry_bars[symbol] = self.bar_count
            self.manage_trailing_stop(
                symbol,
                prices[symbol],
                opened,
            )
        for symbol in self.instruments:
            if symbol not in held:
                self.entry_bars.pop(symbol, None)

        if any(
            info.get("instrument") in self.instruments
            for info in pending.values()
        ):
            return

        open_symbols = {
            info.get("instrument")
            for info in opened.values()
            if info.get("instrument") in self.instruments
        }
        quantities = {
            symbol: float(
                positions.get(symbol, {}).get("netVolume", 0.0)
            )
            for symbol in self.instruments
        }
        total_exposure = sum(
            quantities[symbol]
            * prices[symbol]
            * self.contract_multiplier[symbol]
            for symbol in self.instruments
        )

        for symbol in self.instruments:
            eligible = scores[symbol] > self.entry_score_threshold
            previous_state = self.signal_states.get(symbol)
            if previous_state is eligible:
                self.signal_counts[symbol] += 1
            else:
                self.signal_states[symbol] = eligible
                self.signal_counts[symbol] = 1
            confirmed = (
                self.signal_counts[symbol] >= self.confirm_bars
            )
            is_held = quantities[symbol] > 1e-8

            if is_held:
                held_bars = (
                    self.bar_count - self.entry_bars[symbol]
                )
                if (
                    confirmed
                    and not eligible
                    and held_bars >= self.min_hold_bars
                ):
                    if not self.close_symbol(symbol, opened):
                        self.evt.consoleLog(
                            "EXIT SKIPPED: no opened trade record",
                            symbol,
                        )
                continue

            if (
                not confirmed
                or not eligible
                or symbol in open_symbols
            ):
                continue

            submitted_exposure = self.open_symbol(
                symbol,
                prices[symbol],
                ab,
                total_exposure,
            )
            if submitted_exposure is not None:
                total_exposure += submitted_exposure

    def close_symbol(self, symbol, opened):
        submitted = False
        for trade_id, info in list(opened.items()):
            if info.get("instrument") != symbol:
                continue
            order = AlgoAPIUtil.OrderObject(
                tradeID=trade_id,
                openclose="close",
            )
            self.evt.sendOrder(order)
            submitted = True
        return submitted

    def open_symbol(
        self, symbol, price, ab, current_total_exposure
    ):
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

        features = self.daily_feature_cache.get(symbol, {})
        atr = features.get("atr")
        garch_sigma = features.get("garch_sigma")
        stop_distance = None
        if atr is not None and atr > 0:
            stop_distance = self.atr_multiple * atr
        if garch_sigma is not None:
            garch_distance = (
                price
                * self.garch_stop_multiple
                * garch_sigma
            )
            stop_distance = (
                garch_distance
                if stop_distance is None
                else max(stop_distance, garch_distance)
            )

        if (
            stop_distance is None
            or not math.isfinite(stop_distance)
            or stop_distance <= 0
        ):
            self.evt.consoleLog(
                "ENTRY SKIPPED: volatility stop unavailable",
                symbol,
            )
            return None

        multiplier = self.contract_multiplier[symbol]
        risk_budget = nav * self.risk_fraction_per_symbol
        risk_quantity = math.floor(
            risk_budget / (stop_distance * multiplier)
        )
        symbol_allocation = min(
            self.target_weights[symbol]
            * self.max_total_allocation,
            self.max_symbol_allocation,
        )
        symbol_budget = nav * symbol_allocation
        total_room = max(
            0.0,
            nav * self.max_total_allocation
            - current_total_exposure,
        )
        allocation_budget = min(
            available,
            symbol_budget,
            total_room,
        )
        allocation_quantity = math.floor(
            allocation_budget
            / (
                price
                * multiplier
                * (
                    1.0
                    + self.fee_rate
                    + self.slippage_buffer_rate
                )
            )
        )
        quantity = min(risk_quantity, allocation_quantity)
        if quantity < 1:
            self.evt.consoleLog(
                "INSUFFICIENT RISK-SIZED BUDGET:",
                symbol,
                "risk quantity:", risk_quantity,
                "allocation quantity:", allocation_quantity,
            )
            return None

        stop_price = price - stop_distance
        if not math.isfinite(stop_price) or stop_price <= 0:
            return None

        order = AlgoAPIUtil.OrderObject(
            instrument=symbol,
            openclose="open",
            buysell=1,
            ordertype=0,
            volume=float(quantity),
            stopLossLevel=stop_price,
        )
        self.evt.sendOrder(order)
        self.evt.consoleLog(
            "HYBRID BUY SUBMITTED:",
            symbol,
            "volume:", quantity,
            "stop:", stop_price,
            "ATR:", atr,
            "GARCH sigma:", garch_sigma,
            "target allocation:", symbol_allocation,
        )
        return quantity * price * multiplier

    def manage_trailing_stop(
        self, symbol, latest_close, opened
    ):
        features = self.daily_feature_cache.get(symbol, {})
        atr = features.get("atr")
        garch_sigma = features.get("garch_sigma")
        stop_distance = None
        if atr is not None and atr > 0:
            stop_distance = self.atr_multiple * atr
        if garch_sigma is not None:
            garch_distance = (
                latest_close
                * self.garch_stop_multiple
                * garch_sigma
            )
            stop_distance = (
                garch_distance
                if stop_distance is None
                else max(stop_distance, garch_distance)
            )
        if stop_distance is None:
            return

        proposed_stop = latest_close - stop_distance
        if (
            not math.isfinite(proposed_stop)
            or proposed_stop <= 0
        ):
            return

        for trade_id, position_data in opened.items():
            if position_data.get("instrument") != symbol:
                continue
            current_stop = position_data.get("stopLossLevel")
            if (
                current_stop is None
                or proposed_stop > float(current_stop)
            ):
                self.evt.update_opened_order(
                    tradeID=trade_id,
                    sl=proposed_stop,
                )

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
