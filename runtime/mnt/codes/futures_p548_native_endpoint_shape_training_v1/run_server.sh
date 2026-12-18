#!/usr/bin/env bash
set -euo pipefail
run=futures_p548_native_endpoint_shape_training_v1
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
export PYTHONPATH=/mnt/codes/futures_p304_native_label_uniqueness_v1:/mnt/codes/futures_p236_native_convex_gate_capacity_v1:/mnt/codes/futures_p241_native_response_orthogonality_v1:/mnt/codes/futures_p259_native_covariance_transfer_v1:/mnt/codes/futures_p260_native_latent_price_v1:/mnt/codes/futures_p263_native_trend_curvature_v1:/mnt/codes/futures_p264_native_trend_attribution_v1:/mnt/codes/futures_p4_spillover_v1:/mnt/codes/futures_p267_native_peer_trend_v1:/mnt/codes/futures_p271_native_clocked_peer_shocks_v1:/mnt/codes/futures_p274_native_peer_shock_horizon_v1:/mnt/codes/futures_p276_native_peer_lag_curve_v1:/mnt/codes/futures_p282_native_partial_market_filter_v1:/mnt/codes/futures_p284_native_range_reentry_v1:/mnt/codes/futures_p285_native_nonlinear_range_v1:/mnt/codes/futures_p299_native_peer_position_breadth_v1
export PYTHONPATH="/mnt/codes/futures_p316_native_peer_factor_exact_v1:$PYTHONPATH"
export PYTHONPATH="/mnt/codes/futures_p317_native_joint_position_v1:$PYTHONPATH"
export PYTHONPATH="/mnt/codes/futures_p323_native_projection_loss_v1:$PYTHONPATH"
export PYTHONPATH="/mnt/codes/futures_p324_native_overlap_projection_v1:$PYTHONPATH"
export PYTHONPATH="/mnt/codes/futures_p336_native_peer_innovations_v1:$PYTHONPATH"
export PYTHONPATH="/mnt/codes/futures_p352_native_peer_percentiles_v1:$PYTHONPATH"
export PYTHONPATH="/mnt/codes/futures_p357_native_joint_recent_v1:/mnt/codes/futures_p360_native_price_flow_loops_v1:$PYTHONPATH"
export PYTHONPATH="/mnt/codes/futures_p369_native_return_magnitude_v2:$PYTHONPATH"
export PYTHONPATH="/mnt/codes/futures_p373_native_kernel_interactions_v1:$PYTHONPATH"
export PYTHONPATH="/mnt/codes/futures_p343_native_trade_dispersion_v1:/mnt/codes/futures_p86_turnover_bounds_v1:/mnt/codes/futures_p83_supervised_quote_v1:/mnt/codes/futures_p73_turnover_grid_v1:$PYTHONPATH"
export PYTHONPATH="/mnt/codes/futures_p385_native_completed_day_paths_v1:$PYTHONPATH"
export PYTHONPATH="/mnt/codes/futures_p388_native_daily_peer_lead_lag_v1:$PYTHONPATH"
export PYTHONPATH="/mnt/codes/futures_p390_native_gap_first_passage_v1:/mnt/codes/futures_p371_native_p360_gap_attribution_v1:$PYTHONPATH"
export PYTHONPATH="/mnt/codes/futures_p372_native_isolated_late_v1:$PYTHONPATH"
export PYTHONPATH="/mnt/codes/futures_p379_native_frozen_eras_v1:$PYTHONPATH"
export PYTHONPATH="/mnt/codes/futures_p401_native_exact_reopen_pair_v1:/mnt/codes/futures_p405_native_synchronized_factor_v2:/mnt/codes/futures_p392_native_reopen_horizon_supervision_v1:$PYTHONPATH"
export PYTHONPATH="/mnt/codes/futures_p402_native_session_capacity_v1:/mnt/codes/futures_p384_native_exact_group_library_v1:$PYTHONPATH"
export PYTHONPATH="/mnt/codes/futures_p407_native_library_transfer_v1:$PYTHONPATH"
export PYTHONPATH="/mnt/codes/futures_p409_native_projected_path_gradients_v2:$PYTHONPATH"
export PYTHONPATH="/mnt/codes/futures_p408_native_interval_filter_v1:$PYTHONPATH"
export PYTHONPATH="/mnt/codes/futures_p447_native_entry_cost_v1:$PYTHONPATH"
export PYTHONPATH="/mnt/codes/futures_p449_native_entry_timing_v1:$PYTHONPATH"
export PYTHONPATH="/mnt/codes/futures_p451_native_entry_activity_clock_v1:$PYTHONPATH"
export PYTHONPATH="/mnt/codes/futures_p404_native_long_history_robust_v1:/mnt/codes/futures_p429_native_sequence_clocks_v1:$PYTHONPATH"
export PYTHONPATH="/mnt/codes/futures_p459_native_long_multiscale_history_v1:$PYTHONPATH"
export PYTHONPATH="/mnt/codes/futures_p461_native_dense_long_history_v1:$PYTHONPATH"
export PYTHONPATH="/mnt/codes/futures_p480_native_dense_patch_network_v1:$PYTHONPATH"
export PYTHONPATH="/mnt/codes/futures_p484_native_quarter_sample_patch_v1:$PYTHONPATH"
export PYTHONPATH="/mnt/codes/futures_p487_native_patch_training_passes_v1:$PYTHONPATH"
while read -r available < <(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits); do
    if (( available >= 4096 )); then break; fi
    printf 'Waiting for CUDA memory, available %s MiB\n' "$available"
    sleep 30
done
export PYTHONPATH="/mnt/codes/futures_p490_native_full_patch_coverage_v1:$PYTHONPATH"
export PYTHONPATH="/mnt/codes/futures_p497_native_teacher_residual_v1:$PYTHONPATH"
export PYTHONPATH="/mnt/codes/futures_p515_native_return_distribution_v1:$PYTHONPATH"
export PYTHONPATH="/mnt/codes/futures_p530_native_patch_mixing_v1:$PYTHONPATH"
export PYTHONPATH="/mnt/codes/futures_p539_native_clock_conditioned_heads_v1:$PYTHONPATH"
exec /root/miniconda3/envs/myconda/bin/python -u -B "/mnt/codes/$run/replay_endpoint_shape.py" /mnt/datasets/minDataSum /mnt/logs "/mnt/logs/$run"
