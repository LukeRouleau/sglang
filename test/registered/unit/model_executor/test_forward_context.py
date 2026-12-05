"""Unit tests for ForwardContext forward_mode propagation across batch preparation."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.model_executor.forward_context import (
    ForwardContext,
    forward_context,
    get_forward_context,
    has_forward_context,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner.eager_runner import EagerRunner
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, enter_scope

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _batch(
    mode: ForwardMode,
    *,
    moe_bound=lambda: "bound",
    dp_rows=lambda: "rows",
) -> SimpleNamespace:
    return SimpleNamespace(
        forward_mode=mode,
        batch_size=0 if mode.is_idle() else 1,
        input_ids=[0],
        positions=[0],
        needs_forward_metadata_init=lambda: False,
        is_target_verify=mode.is_target_verify,
        moe_num_token_non_padded=moe_bound,
        moe_dp_real_rows=dp_rows,
    )


class TestForwardContext(CustomTestCase):
    def test_nested_forward_context_tracks_rebound_batch_mode_and_restores(self):
        """Post-preparation re-entry (e.g., IDLE -> EXTEND under DP MLP-sync or
        MIXED -> EXTEND in EagerRunner) must publish the prepared forward_mode
        and restore the outer mode on exit, including after an exception."""
        backend_a = object()
        backend_b = object()
        outer_batch = _batch(ForwardMode.IDLE)
        prepared_batch = _batch(ForwardMode.EXTEND)

        with forward_context(
            ForwardContext(attn_backend=backend_a), forward_batch=outer_batch
        ):
            self.assertEqual(get_forward_context().forward_mode, ForwardMode.IDLE)

            # A backend-only child override (e.g., attention backend swap or TBO child)
            # inherits the active forward_mode and MoE getters when forward_batch is omitted.
            with forward_context(ForwardContext(attn_backend=backend_b)):
                self.assertIs(get_forward_context().attn_backend, backend_b)
                self.assertEqual(get_forward_context().forward_mode, ForwardMode.IDLE)
                self.assertIs(
                    get_forward_context().moe_num_token_non_padded,
                    outer_batch.moe_num_token_non_padded,
                )

            # An explicit forward_mode on the child context wins when forward_batch is omitted,
            # while still inheriting unset MoE getters from the outer context.
            with forward_context(
                ForwardContext(
                    attn_backend=backend_b, forward_mode=ForwardMode.TARGET_VERIFY
                )
            ):
                self.assertEqual(
                    get_forward_context().forward_mode, ForwardMode.TARGET_VERIFY
                )
                self.assertIs(
                    get_forward_context().moe_num_token_non_padded,
                    outer_batch.moe_num_token_non_padded,
                )

            with self.assertRaisesRegex(RuntimeError, "forward failed"):
                with forward_context(
                    get_forward_context(), forward_batch=prepared_batch
                ):
                    self.assertEqual(
                        get_forward_context().forward_mode, ForwardMode.EXTEND
                    )
                    raise RuntimeError("forward failed")

            self.assertEqual(get_forward_context().forward_mode, ForwardMode.IDLE)

        self.assertFalse(has_forward_context())

    def test_eager_runner_publishes_effective_mode_to_model_forward(self):
        """EagerRunner.execute normalizes MIXED -> EXTEND and re-enters
        forward_context with the post-preparation batch before model.forward."""
        enter_scope(self, get_context().override_server_args())
        seen_modes = []

        def model_forward(input_ids, positions, forward_batch, **kwargs):
            seen_modes.append(
                (forward_batch.forward_mode, get_forward_context().forward_mode)
            )
            return "ok"

        model_runner = SimpleNamespace(
            model=SimpleNamespace(forward=model_forward),
            device="cpu",
            attn_backend=SimpleNamespace(
                init_forward_metadata=lambda batch: None,
                resolve_prefill_shared_read_ends=lambda batch: None,
                forward_metadata=None,
            ),
            device_timer=None,
            _pp_kwargs=lambda pp: {},
            _extend_forward_kwargs=lambda batch, pp: {},
        )
        runner = EagerRunner.__new__(EagerRunner)
        runner.model_runner = model_runner
        runner.load_batch = lambda batch, pp=None, **kw: batch

        for initial_mode, post_prep_mode, expected_mode in (
            (ForwardMode.DECODE, ForwardMode.DECODE, ForwardMode.DECODE),
            (ForwardMode.IDLE, ForwardMode.EXTEND, ForwardMode.EXTEND),
            (ForwardMode.MIXED, ForwardMode.MIXED, ForwardMode.EXTEND),
            (
                ForwardMode.TARGET_VERIFY,
                ForwardMode.TARGET_VERIFY,
                ForwardMode.TARGET_VERIFY,
            ),
            (ForwardMode.IDLE, ForwardMode.IDLE, ForwardMode.IDLE),
        ):
            with self.subTest(initial=initial_mode, post_prep=post_prep_mode):
                seen_modes.clear()
                incoming = _batch(initial_mode)
                with (
                    patch.object(runner, "model_context", return_value=nullcontext()),
                    forward_context(
                        ForwardContext(attn_backend=model_runner.attn_backend),
                        forward_batch=incoming,
                    ),
                ):
                    # Simulate ModelRunner._prepare_eager_forward_batch (e.g., DP MLP-sync
                    # relabeling IDLE -> EXTEND after _forward_raw opened the outer context).
                    incoming.forward_mode = post_prep_mode
                    self.assertEqual(runner.execute(incoming), "ok")
                    # Outer context retains the pre-preparation mode until _forward_raw exits.
                    self.assertEqual(get_forward_context().forward_mode, initial_mode)

                self.assertEqual(seen_modes, [(expected_mode, expected_mode)])


if __name__ == "__main__":
    unittest.main()
