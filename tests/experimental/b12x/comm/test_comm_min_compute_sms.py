"""Regression tests for b12x comm spin-barrier min_compute_sms and Green Context occupancy."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from b12x._lib.utils import device as device_utils
from b12x._lib.utils.device import (
    get_num_sm,
    get_visible_sm_count,
    require_min_compute_sms,
    track_capture_min_compute_sms,
)


def _require_sm120() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    major, minor = torch.cuda.get_device_capability(0)
    if (major, minor) not in {(12, 0), (12, 1)}:
        pytest.skip(f"requires SM120/SM121, got SM{major}{minor}")


def _stub_compile(recorded: list[tuple[object, ...]]):
    def fake_compile(*_args, **_kwargs):
        def raw(*call_args):
            recorded.append(call_args)

        return raw

    return fake_compile


def test_pcie_spin_barrier_launchers_record_min_compute_sms_and_reject_undersized_partition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.comm.interleaved_topk import _cute as interleaved_topk_cute
    from b12x.comm.pcie import (
        _dcp_a2a_cute,
        _dcp_topk_cute,
        _hierarchical_cute,
        _island_rs_cute,
        _island_v4_mix,
        _island_v4_wide,
        _kimi_route_cute,
        _oneshot_cute,
        _ring_gather_cute,
        _runtime_gather_cute,
        _tp8_ro_fused_cute,
        _twoshot_bf16_cute,
        _twoshot_cute,
        _vocab_argmax_cute,
        _word_exchange,
    )

    active_sms = {"value": 188}
    monkeypatch.setattr(device_utils, "_offline_compile_active", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(
        device_utils,
        "_normalize_cuda_device",
        lambda _dev=None: (torch.device("cuda", 0), 0),
    )
    monkeypatch.setattr(
        device_utils,
        "get_active_sm_count",
        lambda _dev=None, stream=None, available_sms=None: (
            int(available_sms) if available_sms is not None else active_sms["value"]
        ),
    )

    fake_stream = 0
    for mod in (
        _island_v4_wide,
        _island_v4_mix,
        _island_rs_cute,
        _tp8_ro_fused_cute,
        _oneshot_cute,
        _twoshot_cute,
        _twoshot_bf16_cute,
        _dcp_a2a_cute,
        _dcp_topk_cute,
        _hierarchical_cute,
        _vocab_argmax_cute,
        _word_exchange,
        _runtime_gather_cute,
        _ring_gather_cute,
        _kimi_route_cute,
        interleaved_topk_cute,
    ):
        monkeypatch.setattr(mod, "current_cuda_stream", lambda: fake_stream)
        if hasattr(mod, "cuda_stream_from_int_or_current"):
            monkeypatch.setattr(
                mod, "cuda_stream_from_int_or_current", lambda _s: fake_stream
            )
        if hasattr(mod, "b12x_compile"):
            monkeypatch.setattr(mod, "b12x_compile", _stub_compile([]))
        if hasattr(mod, "compile_kernel"):
            monkeypatch.setattr(mod, "compile_kernel", _stub_compile([]))

    monkeypatch.setattr(torch.cuda, "device", lambda _idx: pytest.MonkeyPatch.context())

    slabs16 = tuple(256 * (i + 1) for i in range(16))
    slabs8 = tuple(256 * (i + 1) for i in range(8))

    cases: list[tuple[str, int, object]] = []

    # _island_v4_wide
    _island_v4_wide.get_island_resnorm7168_wide_launcher.cache_clear()
    _island_v4_wide.get_island_norm3584_wide_launcher.cache_clear()
    _island_v4_wide.get_island_mix7168_wide_launcher.cache_clear()
    try:
        r_wide_res = _island_v4_wide.get_island_resnorm7168_wide_launcher(
            0, 48, 0, blocks=64
        )
        cases.append(
            (
                "island_v4_resnorm7168_wide",
                64,
                lambda fn=r_wide_res: fn(
                    slabs16,
                    16,
                    32,
                    48,
                    64,
                    80,
                    256,
                    512,
                    768,
                    1024,
                    7168,
                    7168,
                    7168,
                    1e-6,
                    64,
                ),
            )
        )
        r_wide_n3584 = _island_v4_wide.get_island_norm3584_wide_launcher(
            0, 40, 0, blocks=48
        )
        cases.append(
            (
                "island_v4_norm3584_wide",
                48,
                lambda fn=r_wide_n3584: fn(
                    slabs16, 16, 32, 48, 64, 256, 512, 768, 1024, 1e-6, 48
                ),
            )
        )
        r_wide_mix = _island_v4_wide.get_island_mix7168_wide_launcher(
            0, 48, 2, 0, 1, False, False, 0, blocks=60
        )
        cases.append(
            (
                "island_v4_mix7168_wide",
                60,
                lambda fn=r_wide_mix: fn(
                    slabs16,
                    16,
                    32,
                    48,
                    64,
                    80,
                    96,
                    112,
                    128,
                    256,
                    512,
                    768,
                    1024,
                    7168,
                    7168,
                    7168,
                    7168,
                    7168,
                    1e-6,
                    1e-6,
                    60,
                ),
            )
        )

        # _island_v4_mix
        _island_v4_mix.get_island_mix7168_launcher.cache_clear()
        r_mix = _island_v4_mix.get_island_mix7168_launcher(
            0, 8, 2, 0, 1, False, False, 0, blocks=40
        )
        cases.append(
            (
                "island_v4_mix7168",
                40,
                lambda fn=r_mix: fn(
                    slabs16,
                    16,
                    32,
                    48,
                    64,
                    80,
                    96,
                    112,
                    128,
                    256,
                    512,
                    768,
                    1024,
                    7168,
                    7168,
                    7168,
                    7168,
                    7168,
                    1e-6,
                    1e-6,
                    40,
                ),
            )
        )

        # _island_rs_cute
        _island_rs_cute.get_island_rs_launcher.cache_clear()
        _island_rs_cute.get_island_norm3584_launcher.cache_clear()
        _island_rs_cute.get_island_resnorm7168_launcher.cache_clear()
        r_rs = _island_rs_cute.get_island_rs_launcher(16, 0, 0)
        cases.append(
            (
                "island_rs",
                32,
                lambda fn=r_rs: fn(slabs16, 16, 32, 256, 512, 768, 1024, 7168, 32),
            )
        )
        r_n3584 = _island_rs_cute.get_island_norm3584_launcher(0, 8, 0, blocks=24)
        cases.append(
            (
                "island_v4_norm3584",
                24,
                lambda fn=r_n3584: fn(
                    slabs16, 16, 32, 48, 64, 256, 512, 768, 1024, 1e-6, 24
                ),
            )
        )
        r_res7168 = _island_rs_cute.get_island_resnorm7168_launcher(0, 8, 0, blocks=28)
        cases.append(
            (
                "island_v4_resnorm7168",
                28,
                lambda fn=r_res7168: fn(
                    slabs16,
                    16,
                    32,
                    48,
                    64,
                    80,
                    256,
                    512,
                    768,
                    1024,
                    7168,
                    7168,
                    7168,
                    1e-6,
                    28,
                ),
            )
        )

        # _tp8_ro_fused_cute (grid = ab + rows)
        _tp8_ro_fused_cute.get_tp8_ro_mix7168_launcher.cache_clear()
        _tp8_ro_fused_cute.get_tp8_ro_norm3584_launcher.cache_clear()
        _tp8_ro_fused_cute.get_tp8_ro_resnorm7168_launcher.cache_clear()
        r_tp8_mix = _tp8_ro_fused_cute.get_tp8_ro_mix7168_launcher(
            0, 16, 12, 256, "remote_push_full", True, 0, 2, 0, 1, False, False, 0
        )
        cases.append(
            (
                "tp8_ro_mix7168",
                28,
                lambda fn=r_tp8_mix: fn(
                    16,
                    32,
                    48,
                    64,
                    80,
                    96,
                    112,
                    128,
                    144,
                    160,
                    176,
                    1024,
                    2048,
                    7168,
                    7168,
                    7168,
                    7168,
                    7168,
                    1e-6,
                    1e-6,
                    0,
                ),
            )
        )
        r_tp8_n3584 = _tp8_ro_fused_cute.get_tp8_ro_norm3584_launcher(
            0, 12, 8, 256, "remote_push_full", True, 0, 0
        )
        cases.append(
            (
                "tp8_ro_norm3584",
                20,
                lambda fn=r_tp8_n3584: fn(
                    16, 32, 48, 64, 80, 96, 112, 1024, 2048, 1e-6, 0
                ),
            )
        )
        r_tp8_res = _tp8_ro_fused_cute.get_tp8_ro_resnorm7168_launcher(
            0, 20, 16, 256, "remote_push_full", True, 0, 0
        )
        cases.append(
            (
                "tp8_ro_resnorm7168",
                36,
                lambda fn=r_tp8_res: fn(
                    16,
                    32,
                    48,
                    64,
                    80,
                    96,
                    112,
                    128,
                    1024,
                    2048,
                    7168,
                    7168,
                    7168,
                    1e-6,
                    0,
                ),
            )
        )

        # _oneshot_cute
        _oneshot_cute.get_oneshot_launcher.cache_clear()
        _oneshot_cute.get_fused_oneshot_launcher.cache_clear()
        r_one = _oneshot_cute.get_oneshot_launcher(
            "bfloat16", 4, 0, True, True, 0, "pull", 256, 0
        )
        cases.append(
            (
                "pcie_oneshot",
                36,
                lambda fn=r_one: fn(16, 32, 48, 64, 512, 0, 0, 0, 0, 0, 0, 36),
            )
        )
        r_fused = _oneshot_cute.get_fused_oneshot_launcher(
            "bfloat16", 4, 0, "stage_pull", False, False, True, 0, 256, 0
        )
        cases.append(
            (
                "pcie_oneshot_fused",
                44,
                lambda fn=r_fused: fn(
                    16, 32, 48, 64, 80, 96, 112, 640, 4, 1, 2560, 0, 1e-6, 44
                ),
            )
        )

        # _twoshot_cute + _twoshot_bf16_cute
        _twoshot_cute.get_twoshot_launcher.cache_clear()
        r_ts = _twoshot_cute.get_twoshot_launcher(
            "reduce_scatter", 4, 0, True, 0, 256, 128, 0
        )
        cases.append(
            (
                "pcie_twoshot",
                64,
                lambda fn=r_ts: fn(
                    16, 32, slabs8, slabs8, 64, 0, 8, 0, 1, 256, 4, 128, 64
                ),
            )
        )
        _twoshot_bf16_cute.get_twoshot_bf16_launcher.cache_clear()
        _twoshot_bf16_cute.get_twoshot_bf16_allreduce_launcher.cache_clear()
        r_ts16 = _twoshot_bf16_cute.get_twoshot_bf16_launcher(
            "reduce_scatter", 4, 0, True, 0, 256, 128, 0
        )
        cases.append(
            (
                "pcie_twoshot_bf16",
                56,
                lambda fn=r_ts16: fn(16, slabs16, slabs16, 64, 0, 8, 256, 64, 256, 56),
            )
        )
        r_ts16_ar = _twoshot_bf16_cute.get_twoshot_bf16_allreduce_launcher(
            4, 0, True, 0, 256, 128, 0
        )
        cases.append(
            (
                "pcie_twoshot_bf16_ar",
                52,
                lambda fn=r_ts16_ar: fn(
                    16, slabs16, slabs16, 64, 0, 256, 512, 64, 256, 52
                ),
            )
        )

        # _dcp_a2a_cute + _dcp_topk_cute
        _dcp_a2a_cute._get_compiled_lse_reduce_scatter.cache_clear()
        _dcp_a2a_cute._get_compiled_all_gather_heads.cache_clear()
        _dcp_a2a_cute._get_compiled_all_gather_pair.cache_clear()
        r_lse = _dcp_a2a_cute._get_compiled_lse_reduce_scatter(
            4, 0, "bfloat16", 256, True
        )
        cases.append(
            (
                "pcie_dcp_lse",
                64,
                lambda fn=r_lse: fn(
                    16,
                    32,
                    48,
                    slabs8[:4],
                    slabs8[:4],
                    256,
                    4,
                    16,
                    128,
                    2048,
                    128,
                    512,
                    128,
                    True,
                    1,
                    64,
                ),
            )
        )
        r_agh = _dcp_a2a_cute._get_compiled_all_gather_heads(4, 0, 256, True)
        cases.append(
            (
                "pcie_dcp_agh",
                48,
                lambda fn=r_agh: fn(
                    16, 32, slabs8[:4], slabs8[:4], 4, 4, 128, 2, 1, 48
                ),
            )
        )
        r_agp = _dcp_a2a_cute._get_compiled_all_gather_pair(
            4, 0, 256, True, False, row_blocks=32
        )
        cases.append(
            (
                "pcie_dcp_agp",
                24,
                lambda fn=r_agp: fn(
                    16, 32, 48, 64, 80, 96, slabs8[:4], slabs8[:4], 24, 32, 16, 1
                ),
            )
        )
        _dcp_topk_cute._get_compiled_topk_stage.cache_clear()
        r_topk = _dcp_topk_cute._get_compiled_topk_stage(4, 0, 8, 256)
        cases.append(
            (
                "pcie_dcp_topk",
                40,
                lambda fn=r_topk: fn(
                    16, 32, None, slabs8[:4], slabs8[:4], 4, 64, 40, False
                ),
            )
        )

        # _hierarchical_cute, _vocab_argmax_cute, _word_exchange, _runtime_gather_cute, _ring_gather_cute, _kimi_route_cute, interleaved_topk
        _hierarchical_cute.get_hierarchical_launcher.cache_clear()
        r_hier = _hierarchical_cute.get_hierarchical_launcher(16, 0, 0)
        cases.append(
            (
                "pcie_hierarchical",
                32,
                lambda fn=r_hier: fn(
                    slabs16, 16, 32, 256, 512, 768, 1024, 1280, 1536, 4096, 32
                ),
            )
        )
        _vocab_argmax_cute.get_vocab_argmax_launcher.cache_clear()
        r_va = _vocab_argmax_cute.get_vocab_argmax_launcher(
            8, 0, 0, wait_nanosleep_cycles=0
        )
        cases.append(
            (
                "pcie_vocab_argmax",
                8,
                lambda fn=r_va: fn(slabs8, 16, 32, 48, 1024, 1024, 1024, 8),
            )
        )
        _word_exchange.compile_word_exchange.cache_clear()
        r_wx = _word_exchange.compile_word_exchange(0, 4, 1024, 256, 16, 128)
        cases.append(
            (
                "pcie_word_exchange",
                16,
                lambda fn=r_wx: fn(16, 32, slabs8[:4], 4096, 256, 512, 8),
            )
        )
        _runtime_gather_cute.compile_selected_gather.cache_clear()
        r_sg_phased = _runtime_gather_cute.compile_selected_gather(
            8, 0, 128, 256, 8, 1, "phased_barrier"
        )
        cases.append(
            (
                "pcie_selected_gather_phased",
                8,
                lambda fn=r_sg_phased: fn(
                    16, 65536, 32, slabs8, slabs8, 2, 4096, 0, 512
                ),
            )
        )
        r_sg_ring = _runtime_gather_cute.compile_selected_gather(
            8, 0, 128, 128, 8, 1, "ring"
        )
        cases.append(
            (
                "pcie_selected_gather_ring",
                8,
                lambda fn=r_sg_ring: fn(16, 65536, 32, slabs8, slabs8, 2, 4096, 0, 512),
            )
        )
        _ring_gather_cute.compile_varlen_ring.cache_clear()
        r_vr = _ring_gather_cute.compile_varlen_ring(8, 0, 4096, 1024)
        cases.append(
            ("pcie_varlen_ring", 8, lambda fn=r_vr: fn(16, 32, slabs8, slabs8, 4096))
        )
        _kimi_route_cute.compile_row_route_tp8.cache_clear()
        _kimi_route_cute.compile_row_route.cache_clear()
        r_kr8 = _kimi_route_cute.compile_row_route_tp8(0, True, rows=12)
        cases.append(
            (
                "pcie_kimi_route_tp8",
                12,
                lambda fn=r_kr8: fn(16, 32, 48, 64, 80, 96, 112, slabs8, slabs8, 1),
            )
        )
        r_kr16 = _kimi_route_cute.compile_row_route(0, True, rows=16)
        cases.append(
            (
                "pcie_kimi_route_tp16",
                16,
                lambda fn=r_kr16: fn(16, 32, 48, 64, 80, 96, 112, slabs16, slabs16, 1),
            )
        )
        interleaved_topk_cute.compile_interleaved_topk_slots.cache_clear()
        r_itk = interleaved_topk_cute.compile_interleaved_topk_slots(4, 0)
        dummy = torch.zeros((18, 4), dtype=torch.int32)
        cases.append(
            (
                "pcie_interleaved_topk",
                18,
                lambda fn=r_itk, t=dummy: fn(
                    t, t, t, t, t, t, t, slabs8[:4], slabs8[:4], 256, 0, 4
                ),
            )
        )

        for name, expected_sms, invoke in cases:
            active_sms["value"] = 188
            with track_capture_min_compute_sms() as tracker:
                invoke()
            assert tracker["min_compute_sms"] == expected_sms, (
                f"{name}: expected min_compute_sms={expected_sms}, got {tracker['min_compute_sms']}"
            )

            active_sms["value"] = expected_sms - 1
            with track_capture_min_compute_sms() as rejected_tracker:
                with pytest.raises(ValueError, match="co-resident SMs"):
                    invoke()
            assert rejected_tracker["min_compute_sms"] == 0, (
                f"{name}: rejected launch must not record min_compute_sms"
            )
    finally:
        for fn in (
            _island_v4_wide.get_island_resnorm7168_wide_launcher,
            _island_v4_wide.get_island_norm3584_wide_launcher,
            _island_v4_wide.get_island_mix7168_wide_launcher,
            _island_v4_mix.get_island_mix7168_launcher,
            _island_rs_cute.get_island_rs_launcher,
            _island_rs_cute.get_island_norm3584_launcher,
            _island_rs_cute.get_island_resnorm7168_launcher,
            _tp8_ro_fused_cute.get_tp8_ro_mix7168_launcher,
            _tp8_ro_fused_cute.get_tp8_ro_norm3584_launcher,
            _tp8_ro_fused_cute.get_tp8_ro_resnorm7168_launcher,
            _oneshot_cute.get_oneshot_launcher,
            _oneshot_cute.get_fused_oneshot_launcher,
            _twoshot_cute.get_twoshot_launcher,
            _twoshot_bf16_cute.get_twoshot_bf16_launcher,
            _twoshot_bf16_cute.get_twoshot_bf16_allreduce_launcher,
            _dcp_a2a_cute._get_compiled_lse_reduce_scatter,
            _dcp_a2a_cute._get_compiled_all_gather_heads,
            _dcp_a2a_cute._get_compiled_all_gather_pair,
            _dcp_topk_cute._get_compiled_topk_stage,
            _hierarchical_cute.get_hierarchical_launcher,
            _vocab_argmax_cute.get_vocab_argmax_launcher,
            _word_exchange.compile_word_exchange,
            _runtime_gather_cute.compile_selected_gather,
            _ring_gather_cute.compile_varlen_ring,
            _kimi_route_cute.compile_row_route_tp8,
            _kimi_route_cute.compile_row_route,
            interleaved_topk_cute.compile_interleaved_topk_slots,
        ):
            fn.cache_clear()


def test_roce_spin_barrier_launchers_record_min_compute_sms_and_reject_undersized_partition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.comm.roce import (
        _allgather_cute,
        _oneshot_cute,
        _ring2_cute,
        _ring_scatter_gather_cute,
        _scatter_gather_cute,
        _twoshot_cute,
        _varlen_cute,
    )

    active_sms = {"value": 48}
    monkeypatch.setattr(device_utils, "_offline_compile_active", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(
        device_utils,
        "_normalize_cuda_device",
        lambda _dev=None: (torch.device("cuda", 0), 0),
    )
    monkeypatch.setattr(
        device_utils,
        "get_active_sm_count",
        lambda _dev=None, stream=None, available_sms=None: (
            int(available_sms) if available_sms is not None else active_sms["value"]
        ),
    )

    for mod in (
        _oneshot_cute,
        _ring2_cute,
        _twoshot_cute,
        _allgather_cute,
        _scatter_gather_cute,
        _ring_scatter_gather_cute,
        _varlen_cute,
    ):
        monkeypatch.setattr(mod, "current_cuda_stream", lambda: 0)
        monkeypatch.setattr(mod, "b12x_compile", _stub_compile([]))
        mod.get_launcher.cache_clear()

    try:
        r_one = _oneshot_cute.get_launcher("bfloat16", 4, 0, 512, 2, 64, 1, 0)
        r_r2 = _ring2_cute.get_launcher("bfloat16", 4, 0, 512, 2, 64, 1, 0)
        r_ts = _twoshot_cute.get_launcher("bfloat16", 4, 0, 512, 64, 1, 8, 0)
        r_ag = _allgather_cute.get_launcher(4, 0, 512, 2, 64, 1, 0)
        r_sg = _scatter_gather_cute.get_launcher(
            "reduce_scatter", "bfloat16", 4, 0, 512, 64, 1, 8, 0
        )
        r_rsg = _ring_scatter_gather_cute.get_launcher(
            "ring_rsag", "bfloat16", 4, 0, 512, 64, 1, 8, 0
        )
        r_vl = _varlen_cute.get_launcher(4, 0, 512, 64, 1, 8, 0)

        cases = [
            (
                "roce_oneshot",
                8,
                lambda: r_one(
                    16, 32, 64, 1024, 64, 128, 192, 256, 4096, 16, 32, 48, 64, 1000, 8
                ),
            ),
            (
                "roce_ring2",
                4,
                lambda: r_r2(
                    16,
                    16,
                    32,
                    0,
                    64,
                    1024,
                    64,
                    128,
                    192,
                    256,
                    4096,
                    16,
                    32,
                    48,
                    64,
                    80,
                    96,
                    112,
                    1000,
                    4,
                ),
            ),
            (
                "roce_twoshot",
                6,
                lambda: r_ts(
                    16,
                    32,
                    64,
                    1024,
                    16,
                    4,
                    64,
                    128,
                    192,
                    4096,
                    256,
                    16,
                    32,
                    48,
                    1000,
                    6,
                ),
            ),
            (
                "roce_allgather",
                8,
                lambda: r_ag(
                    16,
                    32,
                    16,
                    256,
                    16,
                    64,
                    128,
                    192,
                    256,
                    4096,
                    16,
                    32,
                    48,
                    64,
                    1000,
                    8,
                ),
            ),
            (
                "roce_scatter_gather",
                4,
                lambda: r_sg(
                    16,
                    32,
                    64,
                    1024,
                    16,
                    4,
                    64,
                    128,
                    192,
                    4096,
                    256,
                    16,
                    32,
                    48,
                    1000,
                    4,
                ),
            ),
            (
                "roce_ring_scatter_gather",
                4,
                lambda: r_rsg(
                    16,
                    32,
                    64,
                    1024,
                    16,
                    4,
                    64,
                    128,
                    192,
                    4096,
                    256,
                    16,
                    32,
                    48,
                    1000,
                    4,
                ),
            ),
            (
                "roce_varlen",
                4,
                lambda: r_vl(
                    16, 32, 48, 64, 1024, 1, 16, 64, 128, 1024, 256, 16, 32, 48, 1000, 4
                ),
            ),
        ]

        for name, expected_sms, invoke in cases:
            active_sms["value"] = 48
            with track_capture_min_compute_sms() as tracker:
                invoke()
            assert tracker["min_compute_sms"] == expected_sms, (
                f"{name}: expected min_compute_sms={expected_sms}, got {tracker['min_compute_sms']}"
            )

            active_sms["value"] = expected_sms - 1
            with track_capture_min_compute_sms() as rejected_tracker:
                with pytest.raises(ValueError, match="co-resident SMs"):
                    invoke()
            assert rejected_tracker["min_compute_sms"] == 0, (
                f"{name}: rejected launch must not record min_compute_sms"
            )
    finally:
        for mod in (
            _oneshot_cute,
            _ring2_cute,
            _twoshot_cute,
            _allgather_cute,
            _scatter_gather_cute,
            _ring_scatter_gather_cute,
            _varlen_cute,
        ):
            mod.get_launcher.cache_clear()


def test_residency_and_capability_checks_respect_green_context_sm_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.comm.pcie import _dma_kernels, island_row
    from b12x.comm.pcie.pcie_oneshot import _require_full_grid_residency

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(multi_processor_count=188),
    )
    monkeypatch.setattr(
        device_utils, "_active_green_ctx_sm_count", lambda _ord, stream=None: 32
    )
    assert get_visible_sm_count(torch.device("cuda", 0)) == 32
    with pytest.raises(RuntimeError, match="requires at least 64 visible SMs"):
        _require_full_grid_residency(
            owner="test green context",
            required_sms=64,
            device=torch.device("cuda", 0),
            exchange_group=None,
        )

    # Verify DmaKernels.dma_wait_flag and TP8RoRowReduction.resolve_slot emit and enforce SM floors.
    monkeypatch.setattr(device_utils, "_offline_compile_active", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(
        device_utils,
        "_normalize_cuda_device",
        lambda _dev=None: (torch.device("cuda", 0), 0),
    )
    monkeypatch.setattr(
        device_utils,
        "get_active_sm_count",
        lambda _dev=None, stream=None, available_sms=None: 32,
    )
    monkeypatch.setattr(_dma_kernels, "current_cuda_stream", lambda: 0)

    called = []
    dma = _dma_kernels.DmaKernels.__new__(_dma_kernels.DmaKernels)
    dma._launchers = SimpleNamespace(wait_flag=lambda *args: called.append(args))
    with track_capture_min_compute_sms() as dma_tracker:
        dma.dma_wait_flag(64, 128)
    assert dma_tracker["min_compute_sms"] == 1
    assert len(called) == 1

    fake_state = SimpleNamespace(
        device_slot_selection=True,
        slot_bias=0,
        eager_tables=(64,),
        signal_table_address=128,
    )
    fake_owner = SimpleNamespace(
        device=torch.device("cuda", 0),
        _ptr=0,
        _ext=SimpleNamespace(_state=lambda _p: fake_state),
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    tp8_row = island_row.TP8RoRowReduction(
        owner=fake_owner,
        width=7168,
        rows=12,
        transport="remote_push_full",
        plain_region_packs=64,
        plain_capacity_packs=128,
        ar_blocks=16,
        ar_threads=256,
    )
    with track_capture_min_compute_sms() as tp8_tracker:
        assert tp8_row.resolve_slot() == (True, 0, 0, 64, 128)
    assert tp8_tracker["min_compute_sms"] == 28

    tp8_oversized = island_row.TP8RoRowReduction(
        owner=fake_owner,
        width=7168,
        rows=12,
        transport="remote_push_full",
        plain_region_packs=64,
        plain_capacity_packs=128,
        ar_blocks=24,
        ar_threads=256,
    )
    with pytest.raises(ValueError, match="co-resident SMs"):
        tp8_oversized.resolve_slot()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_sm120_green_context_enforces_spin_barrier_occupancy_and_tracks_min_compute_sms() -> (
    None
):
    _require_sm120()
    import cuda.bindings.driver as cu
    from b12x.comm.pcie.pcie_oneshot import _require_full_grid_residency
    from flashinfer.green_ctx import split_device_green_ctx_by_sm_count

    device = torch.device("cuda", 0)
    total_sms = get_num_sm(device)
    assert total_sms >= 64
    streams, resources = split_device_green_ctx_by_sm_count(device, [16])
    small_sms = int(resources[0].sm.smCount)
    assert 8 <= small_sms < total_sms

    assert get_visible_sm_count(device, stream=streams[0]) == small_sms
    with track_capture_min_compute_sms() as tracker:
        require_min_compute_sms(small_sms, device=device, stream=streams[0])
    assert tracker["min_compute_sms"] == small_sms

    with track_capture_min_compute_sms() as failed_tracker:
        with pytest.raises(ValueError, match="co-resident SMs"):
            require_min_compute_sms(small_sms + 1, device=device, stream=streams[0])
    assert failed_tracker["min_compute_sms"] == 0

    st, gctx = cu.cuStreamGetGreenCtx(cu.CUstream(streams[0].cuda_stream))
    assert st == cu.CUresult.CUDA_SUCCESS
    st, green_cu_ctx = cu.cuCtxFromGreenCtx(gctx)
    assert st == cu.CUresult.CUDA_SUCCESS
    st = cu.cuCtxPushCurrent(green_cu_ctx)[0]
    assert st == cu.CUresult.CUDA_SUCCESS
    try:
        _require_full_grid_residency(
            owner="SM120 green context check",
            required_sms=small_sms,
            device=device,
            exchange_group=None,
        )
        with pytest.raises(RuntimeError, match="visible SMs"):
            _require_full_grid_residency(
                owner="SM120 green context check",
                required_sms=small_sms + 1,
                device=device,
                exchange_group=None,
            )
    finally:
        cu.cuCtxPopCurrent()
