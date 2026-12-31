"""Elastic execution primitives for Monza-style hybrid workers."""

try:
    from .hybrid_pool import (
        ElasticHybridPool,
        ElasticWorker,
        GradientCommunicationDomains,
        GradientPayload,
        InterReplicaGradientDomain,
        JoinHandle,
        ReplicaJoinHandle,
        JoinCancelledError,
        JoinState,
        ReplicaRole,
        TorchDistributedRDMATransport,
    )
    _HYBRID_POOL_EXPORTS = [
        "ElasticHybridPool",
        "ElasticWorker",
        "GradientCommunicationDomains",
        "GradientPayload",
        "InterReplicaGradientDomain",
        "JoinHandle",
        "ReplicaJoinHandle",
        "JoinCancelledError",
        "JoinState",
        "ReplicaRole",
        "TorchDistributedRDMATransport",
    ]
except ModuleNotFoundError as exc:  # pragma: no cover - local dev without torch
    if exc.name != "torch":
        raise
    _HYBRID_POOL_EXPORTS = []

from .pipeline_slack import (
    PendingTier2Rebuild,
    PipelineSlackDetector,
    SlackWindowObservation,
    Tier2SlackRebuildController,
)
from .runtime_executor import (
    ManagedRolloutProcess,
    RuntimeElasticExecutor,
    RuntimeReconfigurationResult,
)
try:
    from .gradient_ipc import (
        ElasticGradientClient,
        ElasticGradientServer,
        GradientEndpoint,
        GradientUpdate,
    )
    _GRADIENT_IPC_EXPORTS = [
        "ElasticGradientClient",
        "ElasticGradientServer",
        "GradientEndpoint",
        "GradientUpdate",
    ]
except ModuleNotFoundError as exc:  # pragma: no cover - local dev without torch
    if exc.name != "torch":
        raise
    _GRADIENT_IPC_EXPORTS = []
try:
    from .native_rdma import (
        NativeRDMAConfig,
        NativeRDMAError,
        NativeRDMAFileTransfer,
        NativeRDMAGradientClient,
        NativeRDMAGradientServer,
    )
    _NATIVE_RDMA_EXPORTS = [
        "NativeRDMAConfig",
        "NativeRDMAError",
        "NativeRDMAFileTransfer",
        "NativeRDMAGradientClient",
        "NativeRDMAGradientServer",
    ]
except ModuleNotFoundError as exc:  # pragma: no cover - local dev without torch
    if exc.name != "torch":
        raise
    _NATIVE_RDMA_EXPORTS = []

try:
    from .ring_kernel_ops import (
        HostPinnedRingDescriptor,
        RingKernelAbortedError,
        RingKernelTimeoutError,
        RingTopologyView,
        TwoSMRingKernelExecutor,
    )
    from .consensus_control_plane import (
        ReplicaControlAgent,
        RingConsensusService,
        RingMemberEndpoint,
        RingRoutingSnapshot,
    )
    from .decoupled_ring_transport import (
        DecoupledRingAllReduceTransport,
        LibIbverbsRuntime,
        RingPeerChannelServer,
    )
    from .state_transfer import (
        AsyncSnapshotManager,
        DonorLoadBalancer,
        LiveStateServer,
        assign_load_balanced_donor_lanes,
        get_last_receive_stats,
        query_donor_load,
        receive_live_state,
        receive_live_state_load_balanced,
    )
    _DECOUPLED_RING_EXPORTS = [
        "HostPinnedRingDescriptor",
        "RingKernelAbortedError",
        "RingKernelTimeoutError",
        "RingTopologyView",
        "TwoSMRingKernelExecutor",
        "ReplicaControlAgent",
        "RingConsensusService",
        "RingMemberEndpoint",
        "RingRoutingSnapshot",
        "DecoupledRingAllReduceTransport",
        "LibIbverbsRuntime",
        "RingPeerChannelServer",
        "AsyncSnapshotManager",
        "DonorLoadBalancer",
        "LiveStateServer",
        "assign_load_balanced_donor_lanes",
        "get_last_receive_stats",
        "query_donor_load",
        "receive_live_state",
        "receive_live_state_load_balanced",
    ]
except ModuleNotFoundError as exc:  # pragma: no cover - local dev without torch
    if exc.name != "torch":
        raise
    _DECOUPLED_RING_EXPORTS = []

__all__ = (
    _HYBRID_POOL_EXPORTS
    + _GRADIENT_IPC_EXPORTS
    + [
        "enable_cross_round",
        "ManagedRolloutProcess",
        "RuntimeElasticExecutor",
        "RuntimeReconfigurationResult",
        "PendingTier2Rebuild",
        "PipelineSlackDetector",
        "SlackWindowObservation",
        "Tier2SlackRebuildController",
    ]
    + _NATIVE_RDMA_EXPORTS
    + _DECOUPLED_RING_EXPORTS
)


def enable_cross_round(trainer):
    """Opt a fully initialized, fixed-topology streaming trainer into one-step carry."""
    import os
    import torch.distributed as dist
    from .cross_round import CrossRound
    from .weight_refresh import gradient_only_workers

    cfg = trainer.config
    planner = cfg.global_resource_planner
    engine = trainer.train_engine
    if os.environ.get("MONZA_GRADIENT_READY", "0") != "0":
        raise ValueError("Select one receiver per NCCL lane: disable gradient-ready transfer first")
    if (not gradient_only_workers(cfg) or planner.gradient_transport_backend != "nccl"
            or not planner.tp4_loan_target or cfg.batch_size != 96 or cfg.n_samples != 4
            or cfg.sync_interval != 1 or cfg.ppo_epochs != 1
            or cfg.train_tp_size != 2 or cfg.train_dp_size != 1
            or not trainer._bounded_rollout_production or trainer.start_step != 0
            or engine.optimizer_revision != 0 or getattr(engine, "_cross_round", None) is not None):
        raise ValueError("Require fresh TP2, native waterlevel, one Adam and 24 groups of four")
    if trainer.control is None or dist.get_backend(trainer.control) != "gloo" or dist.get_world_size(trainer.control) != 2:
        raise ValueError("Supply both Core lanes with the same two-rank Gloo control group")
    engine._cross_round = CrossRound(trainer)
