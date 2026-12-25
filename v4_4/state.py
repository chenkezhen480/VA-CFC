"""VA-CfC v4.4 Jump-Flow state encoder and zero-dependency pure-Python runtime.

Separates continuous-time inter-event flow (true elapsed dt, zero event inputs)
from instantaneous liquid impulse injection (unit jump step, event inputs),
so 20-second rapid chat turns are never attenuated by exp(-rate * dt) while
3-minute alarms and multi-hour silences preserve exact continuous-time flow.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

from v4.state import SLEEP_WINDOW_DEFAULT, _parse_local_hm
from v4_3.state import AffectStateV43, VACfCEngineV43

JUMP_DT_HOURS = 1.0
_CONTROL_ONLY_EVENTS = frozenset(("alarm_started", "alarm_ended"))


class AffectStateV44(AffectStateV43):
    """Jump-Flow encoder emitting [optional Flow(raw_dt), optional Jump(1.0)] per real event."""

    def apply_real_event_steps(self, event: Dict[str, object]) -> List[Tuple[List[float], float]]:
        ts_str = str(event["ts"])
        hour, minute, cur_ms = _parse_local_hm(ts_str)
        steps: List[Tuple[List[float], float]] = []

        # Step 1 (Flow): advance continuous time from lastEventTs -> event.ts^- using PRE-event thought context.
        if self.last_event_ts is not None:
            raw_dt = max(0.0, (cur_ms - _parse_local_hm(self.last_event_ts)[2]) / 3600000.0)
            if raw_dt > 0.0:
                pre_has, _, _, pre_cv, pre_cu = self.thought_context(cur_ms)
                x_flow = self._raw_feat(
                    hour,
                    minute,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    1.0 if pre_has else 0.0,
                    pre_cv,
                    pre_cu,
                )
                steps.append((x_flow, raw_dt))

        # Step 2 (Jump): mutate state and apply full liquid event impulse independent of elapsed dt.
        feat_event, _ = super().apply_real_event(event)
        et = str(event["type"])
        if et not in _CONTROL_ONLY_EVENTS:
            steps.append((feat_event, JUMP_DT_HOURS))
        return steps


class VACfCEngineV44(VACfCEngineV43):
    """Zero-dependency pure-Python runtime for VA-CfC v4.4 Jump-Flow weights."""

    def __init__(
        self,
        weights_source: Union[str, Path, Dict[str, object]],
        sleep_window: Optional[List[str]] = None,
        thresholds: Optional[Dict[str, float]] = None,
    ) -> None:
        super().__init__(weights_source, sleep_window, thresholds)
        sw = sleep_window or list(self.factory_model.get("sleep_window_local", SLEEP_WINDOW_DEFAULT))  # type: ignore[arg-type]
        self.state = AffectStateV44(sw)

    def on_event(self, event: Dict[str, object]) -> None:
        self.partner_replied_since_event = False
        steps = self.state.apply_real_event_steps(event)
        for feat, dt in steps:
            _, _, _, _, h_next = self._step_net(feat, self.h, dt)
            self.h = h_next
