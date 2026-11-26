from AlgoAPI import AlgoAPIUtil, AlgoAPI_Backtest
import math


class ADXSingleInstrument:
    def __init__(self):
        self.instrument = None
        self.contract_size = None
        self.last_bar_date = None

        self.fast_period = 10
        self.slow_period = 30
        self.trend_period = 100
        self.atr_period = 14
        self.atr_multiple = 2.5
        self.adx_period = 14
        self.trend_adx_threshold = 25.0
        self.range_adx_threshold = 20.0
        self.rsi_period = 14
        self.rsi_entry_threshold = 30.0
        self.rsi_exit_threshold = 50.0
        self.position_mode = None

        self.garch_return_periods = 252
        self.garch_min_returns = 120
        self.garch_stop_multiple = 2.5

        self.risk_fraction = 0.005
        self.max_allocation = 0.9
        self.fee_rate = 0.001

    def start(self, mEvt):
        instruments = mEvt.get("subscribeList", [])
        if len(instruments) != 1:
            raise ValueError("Select exactly one instrument for this strategy.")

        self.instrument = instruments[0]
        self.evt = AlgoAPI_Backtest.AlgoEvtHandler(self, mEvt)
        contract_spec = self.evt.getContractSpec(self.instrument)
        self.contract_size = float(contract_spec["contractSize"])
        if not math.isfinite(self.contract_size) or self.contract_size <= 0:
            raise ValueError(
                "Contract size must be a finite positive number."
            )

        self.evt.start()

    def on_marketdatafeed(self, md, ab):
        bar_date = md.timestamp.date()
        if bar_date == self.last_bar_date:
            return
        self.last_bar_date = bar_date

        indicator_lookback = max(
            self.trend_period,
            self.slow_period + 1,
            self.atr_period + 1,
            2 * self.adx_period + 1,
            self.rsi_period + 1,
        )
        lookback = max(
            indicator_lookback,
            self.garch_return_periods + 1,
        )
        historical = self.evt.getHistoricalBar(
            {"instrument": self.instrument}, lookback, "D"
        )
        if not historical or len(historical) < indicator_lookback:
            self._log_entry_skip(
                md.timestamp,
                "insufficient daily history",
                {
                    "available_bars": len(historical) if historical else 0,
                    "required_bars": indicator_lookback,
                },
            )
            return

        bars = [historical[key] for key in sorted(historical)]
        try:
            closes = [float(bar["c"]) for bar in bars]
            highs = [float(bar["h"]) for bar in bars]
            lows = [float(bar["l"]) for bar in bars]
        except (KeyError, TypeError, ValueError) as exc:
            self._log_entry_skip(
                md.timestamp,
                "invalid historical bar",
                {"error": str(exc)},
            )
            return

        if any(
            not math.isfinite(value)
            for values in (closes, highs, lows)
            for value in values
        ) or any(
            close <= 0 or low <= 0 or high < low or close < low or close > high
            for close, high, low in zip(closes, highs, lows)
        ):
            self._log_entry_skip(
                md.timestamp,
                "invalid historical OHLC data",
                {"instrument": self.instrument},
            )
            return

        fast_now = sum(closes[-self.fast_period:]) / self.fast_period
        fast_prev = sum(closes[-self.fast_period - 1:-1]) / self.fast_period
        slow_now = sum(closes[-self.slow_period:]) / self.slow_period
        slow_prev = sum(closes[-self.slow_period - 1:-1]) / self.slow_period
        trend_now = sum(closes[-self.trend_period:]) / self.trend_period

        true_ranges = []
        for index in range(1, len(closes)):
            true_ranges.append(
                max(
                    highs[index] - lows[index],
                    abs(highs[index] - closes[index - 1]),
                    abs(lows[index] - closes[index - 1]),
                )
            )
        atr = sum(true_ranges[-self.atr_period:]) / self.atr_period
        latest_close = closes[-1]
        adx = self._calculate_adx(
            highs,
            lows,
            closes,
            self.adx_period,
        )
        rsi = self._calculate_rsi(closes, self.rsi_period)
        if adx is None or rsi is None:
            self._log_entry_skip(
                md.timestamp,
                "ADX or RSI is unavailable",
                {"ADX": adx, "RSI": rsi},
            )
            return

        if adx > self.trend_adx_threshold:
            market_regime = "trend"
        elif adx < self.range_adx_threshold:
            market_regime = "range"
        else:
            market_regime = "neutral"
        self.evt.consoleLog(
            "MARKET REGIME:",
            md.timestamp,
            "ADX:", adx,
            "RSI:", rsi,
            "selected:", market_regime,
        )

        garch_forecast = self._forecast_garch_volatility(closes)
        if garch_forecast is None:
            garch_sigma = None
        else:
            garch_sigma, garch_alpha, garch_beta = garch_forecast

        positions, open_orders, pending_orders = self.evt.getSystemOrders()
        position = float(
            positions.get(self.instrument, {}).get("netVolume", 0.0)
        )
        opened_for_symbol = {
            trade_id: data
            for trade_id, data in open_orders.items()
            if data.get("instrument", self.instrument) == self.instrument
        }
        pending_for_symbol = any(
            data.get("instrument") == self.instrument
            for data in pending_orders.values()
        )
        if pending_for_symbol:
            self._log_entry_skip(
                md.timestamp,
                "pending order exists",
                {"instrument": self.instrument},
            )
            return

        if position > 0:
            if self.position_mode is None:
                self.position_mode = (
                    market_regime
                    if market_regime != "neutral"
                    else "trend"
                )
                self.evt.consoleLog(
                    "POSITION MODE INFERRED:",
                    md.timestamp,
                    self.position_mode,
                )

            if self.position_mode == "range":
                exit_signal = rsi >= self.rsi_exit_threshold
                exit_reason = "RSI reached mean-reversion exit threshold"
            else:
                crossed_down = (
                    fast_prev >= slow_prev and fast_now < slow_now
                )
                exit_signal = (
                    crossed_down or latest_close < trend_now
                )
                exit_reason = "trend exit condition"

            if exit_signal:
                self._close_open_orders(opened_for_symbol)
                self.evt.consoleLog(
                    "POSITION ACTION:",
                    md.timestamp,
                    exit_reason,
                    "mode:",
                    self.position_mode,
                    "existing long position:",
                    position,
                )
            else:
                self._trail_stops(
                    opened_for_symbol,
                    latest_close,
                    atr,
                    garch_sigma,
                )
                self.evt.consoleLog(
                    "POSITION ACTION:",
                    md.timestamp,
                    "manage existing long; no additional entry; mode:",
                    self.position_mode,
                    position,
                )
            return

        if position < 0:
            self.evt.consoleLog(
                "STOP: unexpected short position:", self.instrument, position
            )
            return

        if opened_for_symbol:
            self._log_entry_skip(
                md.timestamp,
                "open trade record exists while net position is zero",
                {"trade_ids": list(opened_for_symbol)},
            )
            return

        self.position_mode = None
        reasons = []
        if market_regime == "neutral":
            reasons.append(
                "ADX is in the neutral zone "
                f"({self.range_adx_threshold}-{self.trend_adx_threshold})"
            )
        elif market_regime == "trend":
            if fast_now <= slow_now:
                reasons.append("fast MA is not above slow MA")
            if latest_close <= trend_now:
                reasons.append("close is not above SMA100")
        elif rsi >= self.rsi_entry_threshold:
            reasons.append(
                "range-market RSI is not below "
                f"{self.rsi_entry_threshold}"
            )

        if atr <= 0:
            reasons.append("ATR is not positive")
        if garch_forecast is None:
            if len(closes) - 1 < self.garch_min_returns:
                reasons.append(
                    "GARCH warm-up "
                    f"({len(closes) - 1}/{self.garch_min_returns} returns)"
                )
            else:
                reasons.append("GARCH forecast unavailable")

        if reasons:
            self._log_entry_skip(
                md.timestamp,
                reasons,
                {
                    "close": latest_close,
                    "fast_now": fast_now,
                    "fast_prev": fast_prev,
                    "slow_now": slow_now,
                    "slow_prev": slow_prev,
                    "SMA100": trend_now,
                    "ATR": atr,
                    "ADX": adx,
                    "regime": market_regime,
                    "RSI": rsi,
                },
            )
            return

        self._open_position(
            latest_close,
            atr,
            garch_sigma,
            garch_alpha,
            garch_beta,
            market_regime,
            ab,
        )

    def _log_entry_skip(self, timestamp, reasons, details=None):
        self.evt.consoleLog(
            "ENTRY SKIPPED:",
            timestamp,
            "reason(s):",
            reasons,
            "details:",
            details,
        )

    def _forecast_garch_volatility(self, closes):
        returns = [
            100.0 * (math.log(closes[index]) - math.log(closes[index - 1]))
            for index in range(1, len(closes))
        ]
        returns = returns[-self.garch_return_periods:]
        if len(returns) < self.garch_min_returns or any(
            not math.isfinite(value) for value in returns
        ):
            return None

        mean_return = sum(returns) / len(returns)
        residuals = [value - mean_return for value in returns]
        long_run_variance = sum(
            value * value for value in residuals
        ) / (len(residuals) - 1)
        if not math.isfinite(long_run_variance) or long_run_variance <= 1e-12:
            return None

        # Variance targeting and Gaussian quasi-likelihood avoid extra packages.
        best_score = math.inf
        best_alpha = None
        best_beta = None
        best_variance = None

        coarse_alphas = range(2, 31, 2)
        coarse_betas = range(50, 100, 2)
        for alpha_percent in coarse_alphas:
            alpha = alpha_percent / 100.0
            for beta_percent in coarse_betas:
                beta = beta_percent / 100.0
                if alpha + beta >= 0.995:
                    continue
                result = self._garch_likelihood(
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

        if best_alpha is None or best_beta is None or best_variance is None:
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
                result = self._garch_likelihood(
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
        if not math.isfinite(forecast_sigma) or forecast_sigma <= 0:
            return None
        return forecast_sigma, best_alpha, best_beta

    def _calculate_rsi(self, closes, period):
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

    def _calculate_adx(self, highs, lows, closes, period):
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
                    positive_dm[index] - smoothed_positive_dm / period
                )
                smoothed_negative_dm += (
                    negative_dm[index] - smoothed_negative_dm / period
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
        for dx in dx_values[period:]:
            adx = (adx * (period - 1) + dx) / period
        return adx

    def _garch_likelihood(
        self, residuals, long_run_variance, alpha, beta
    ):
        omega = (1.0 - alpha - beta) * long_run_variance
        variance = long_run_variance
        negative_log_likelihood = 0.0

        for residual in residuals:
            if not math.isfinite(variance) or variance <= 1e-12:
                return None
            negative_log_likelihood += (
                math.log(variance) + residual * residual / variance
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

    def _open_position(
        self,
        price,
        atr,
        garch_sigma,
        garch_alpha,
        garch_beta,
        strategy_mode,
        ab,
    ):
        available = float(ab.get("availableBalance", 0.0))
        nav = float(ab.get("NAV", 0.0))
        if (
            self.contract_size is None
            or not math.isfinite(available)
            or not math.isfinite(nav)
            or available <= 0
            or nav <= 0
        ):
            self.evt.consoleLog(
                "ENTRY SKIPPED:",
                "invalid buy budget:",
                ab,
            )
            return

        atr_stop_distance = self.atr_multiple * atr
        garch_stop_distance = (
            price * self.garch_stop_multiple * garch_sigma
        )
        stop_distance = max(atr_stop_distance, garch_stop_distance)
        stop_price = price - stop_distance
        if (
            not math.isfinite(stop_distance)
            or stop_distance <= 0
            or not math.isfinite(stop_price)
            or stop_price <= 0
        ):
            self.evt.consoleLog(
                "ENTRY SKIPPED:",
                "invalid stop distance:",
                self.instrument,
                stop_distance,
            )
            return

        risk_budget = nav * self.risk_fraction
        risk_quantity = math.floor(
            risk_budget / (stop_distance * self.contract_size)
        )

        allocation_budget = min(available, nav) * self.max_allocation
        allocation_quantity = math.floor(
            allocation_budget
            / (
                price
                * self.contract_size
                * (1.0 + self.fee_rate)
            )
        )
        quantity = min(risk_quantity, allocation_quantity)
        if quantity < 1:
            self.evt.consoleLog(
                "ENTRY SKIPPED:",
                "risk-sized quantity is below one unit:",
                self.instrument,
                "risk_quantity:", risk_quantity,
                "allocation_quantity:", allocation_quantity,
                "stop_distance:", stop_distance,
            )
            return

        order = AlgoAPIUtil.OrderObject(
            instrument=self.instrument,
            openclose="open",
            buysell=1,
            ordertype=0,
            volume=float(quantity),
            stopLossLevel=stop_price,
        )
        self.evt.sendOrder(order)
        self.position_mode = strategy_mode
        self.evt.consoleLog(
            "BUY SUBMITTED:",
            self.instrument,
            "mode:", strategy_mode,
            "volume:", quantity,
            "stop:", stop_price,
            "GARCH daily sigma:", garch_sigma,
            "GARCH alpha/beta:", garch_alpha, garch_beta,
        )

    def _close_open_orders(self, open_orders):
        if not open_orders:
            self.evt.consoleLog(
                "POSITION HAS NO OPEN TRADE RECORD:", self.instrument
            )
            return

        for trade_id in list(open_orders):
            order = AlgoAPIUtil.OrderObject(
                tradeID=trade_id,
                openclose="close",
            )
            self.evt.sendOrder(order)

    def _trail_stops(self, open_orders, latest_close, atr, garch_sigma):
        stop_distance = self.atr_multiple * atr
        if garch_sigma is not None:
            stop_distance = max(
                stop_distance,
                latest_close * self.garch_stop_multiple * garch_sigma,
            )
        proposed_stop = latest_close - stop_distance
        if not math.isfinite(proposed_stop) or proposed_stop <= 0:
            self.evt.consoleLog(
                "INVALID TRAILING STOP:", self.instrument, proposed_stop
            )
            return

        for trade_id, position_data in open_orders.items():
            current_stop = position_data.get("stopLossLevel")
            if current_stop is None or proposed_stop > float(current_stop):
                self.evt.update_opened_order(
                    tradeID=trade_id,
                    sl=proposed_stop,
                )

    def on_bulkdatafeed(self, isSync, bd, ab):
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


class AlgoEvent:
    """Two independent ADX sleeves sharing a single account and risk budget."""
    def __init__(self):
        self.instruments = ["SPY", "GLD"]
        self.workers = {}

    def start(self, mEvt):
        if set(mEvt.get("subscribeList", [])) != set(self.instruments):
            raise ValueError("Subscribe exactly to SPY and GLD.")
        self.evt = AlgoAPI_Backtest.AlgoEvtHandler(self, mEvt)
        for symbol in self.instruments:
            worker = ADXSingleInstrument()
            worker.instrument = symbol
            worker.evt = self.evt
            worker.contract_size = float(self.evt.getContractSpec(symbol)["contractSize"])
            if not math.isfinite(worker.contract_size) or worker.contract_size <= 0:
                raise ValueError("Contract size must be finite and positive.")
            worker.risk_fraction = 0.005 / len(self.instruments)
            worker.max_allocation = 0.9 / len(self.instruments)
            self.workers[symbol] = worker
        self.evt.consoleLog("ADX DUAL INSTRUMENT ADAPTER", "instruments:", self.instruments,
                            "risk per sleeve:", 0.0025, "allocation per sleeve:", 0.45)
        self.evt.start()

    def on_marketdatafeed(self, md, ab):
        worker = self.workers.get(md.instrument)
        if worker is not None:
            worker.on_marketdatafeed(md, ab)

    def on_bulkdatafeed(self, isSync, bd, ab):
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
