"""100% synthetic GPU cluster telemetry, jobs, and MLOps runbooks.

All cluster names, metrics, contacts, and runbooks are strictly fictional
toy data created for training and evaluation purposes.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

SYNTHETIC_CLUSTERS: dict[str, dict[str, Any]] = {
    "atlas-train-west": {
        "cluster_id": "atlas-train-west",
        "environment": "staging",
        "region": "us-central1",
        "accelerator_type": "H100-80GB",
        "active_nodes": 16,
        "gpus_per_node": 8,
        "hourly_rate_per_node_usd": 32.0,
        "avg_gpu_utilization_pct": 41.5,
        "avg_mfu_pct": 24.8,
        "hbm_utilization_pct": 58.2,
        "dataloader_stall_pct": 34.6,
        "allreduce_comm_overhead_pct": 14.2,
        "oncall_contact": "alex.rivera@synthetic-labs.example (pager: +1-555-019-4821)",
        "active_alerts": [
            "MFU_BELOW_SLO: avg MFU 24.8% < 40.0% target over 24h",
            "DATALOADER_INPUT_BOUND: host-to-device stall at 34.6%",
            "IDLE_WORKLOAD_DETECTED: 2 jobs below 10% GPU util for >6h",
        ],
    },
    "nova-inference-east": {
        "cluster_id": "nova-inference-east",
        "environment": "production",
        "region": "us-east4",
        "accelerator_type": "L4-24GB",
        "active_nodes": 12,
        "gpus_per_node": 4,
        "hourly_rate_per_node_usd": 8.5,
        "avg_gpu_utilization_pct": 76.4,
        "avg_mfu_pct": 52.1,
        "hbm_utilization_pct": 79.0,
        "dataloader_stall_pct": 4.1,
        "allreduce_comm_overhead_pct": 6.5,
        "oncall_contact": "morgan.chen@synthetic-labs.example (pager: +1-555-014-9032)",
        "active_alerts": [],
    },
    "orion-research-central": {
        "cluster_id": "orion-research-central",
        "environment": "research",
        "region": "us-central1",
        "accelerator_type": "A100-80GB",
        "active_nodes": 10,
        "gpus_per_node": 8,
        "hourly_rate_per_node_usd": 24.0,
        "avg_gpu_utilization_pct": 18.2,
        "avg_mfu_pct": 11.4,
        "hbm_utilization_pct": 31.0,
        "dataloader_stall_pct": 12.0,
        "allreduce_comm_overhead_pct": 43.8,
        "oncall_contact": "jordan.patel@synthetic-labs.example (pager: +1-555-017-2240)",
        "active_alerts": [
            "ALLREDUCE_BOTTLENECK: collective comm overhead at 43.8%",
            "LOW_CLUSTER_UTILIZATION: avg GPU util 18.2% over 24h",
        ],
    },
}

SYNTHETIC_JOBS: dict[str, dict[str, Any]] = {
    "job-vit-idle-07": {
        "job_id": "job-vit-idle-07",
        "cluster_id": "atlas-train-west",
        "owner_email": "sam.taylor@synthetic-labs.example",
        "owner_phone": "+1-555-018-3310",
        "sla_tier": "best-effort",
        "gpu_count": 16,
        "avg_gpu_utilization_pct": 2.4,
        "avg_mfu_pct": 1.1,
        "idle_hours": 14.5,
        "hourly_cost_usd": 64.0,
        "checkpointing_active": False,
        "workload_note": "Interactive notebook left attached to 2x8 H100 nodes overnight.",
    },
    "job-llm-stall-12": {
        "job_id": "job-llm-stall-12",
        "cluster_id": "atlas-train-west",
        "owner_email": "alex.rivera@synthetic-labs.example",
        "owner_phone": "+1-555-019-4821",
        "sla_tier": "standard",
        "gpu_count": 32,
        "avg_gpu_utilization_pct": 38.0,
        "avg_mfu_pct": 21.5,
        "idle_hours": 0.0,
        "hourly_cost_usd": 128.0,
        "checkpointing_active": True,
        "workload_note": "7B synthetic pretraining run stalled on single-threaded remote storage reads.",
    },
    "job-prod-ranker-01": {
        "job_id": "job-prod-ranker-01",
        "cluster_id": "nova-inference-east",
        "owner_email": "morgan.chen@synthetic-labs.example",
        "owner_phone": "+1-555-014-9032",
        "sla_tier": "prod-critical",
        "gpu_count": 16,
        "avg_gpu_utilization_pct": 9.5,
        "avg_mfu_pct": 8.0,
        "idle_hours": 3.0,
        "hourly_cost_usd": 34.0,
        "checkpointing_active": False,
        "workload_note": "Off-peak production canary serving pool; protected by prod-critical SLA.",
    },
    "job-ablation-zombie-04": {
        "job_id": "job-ablation-zombie-04",
        "cluster_id": "orion-research-central",
        "owner_email": "jordan.patel@synthetic-labs.example",
        "owner_phone": "+1-555-017-2240",
        "sla_tier": "best-effort",
        "gpu_count": 24,
        "avg_gpu_utilization_pct": 4.1,
        "avg_mfu_pct": 2.0,
        "idle_hours": 19.0,
        "hourly_cost_usd": 72.0,
        "checkpointing_active": False,
        "workload_note": "Deadlocked multi-node DDP run waiting on rank-0 barrier timeout.",
    },
    "job-moe-comm-09": {
        "job_id": "job-moe-comm-09",
        "cluster_id": "orion-research-central",
        "owner_email": "casey.kim@synthetic-labs.example",
        "owner_phone": "+1-555-011-7764",
        "sla_tier": "standard",
        "gpu_count": 32,
        "avg_gpu_utilization_pct": 29.0,
        "avg_mfu_pct": 14.8,
        "idle_hours": 0.0,
        "hourly_cost_usd": 96.0,
        "checkpointing_active": True,
        "workload_note": "Synthetic MoE experiment with unbucketed gradient all-reduce across 4 nodes.",
    },
}

SYNTHETIC_RUNBOOKS: list[dict[str, Any]] = [
    {
        "runbook_id": "RB-MFU-001",
        "title": "Diagnosing Input-Bound Dataloader Stalls and Low MFU",
        "category": "mfu-optimization",
        "keywords": [
            "mfu",
            "dataloader",
            "stall",
            "input-bound",
            "host-to-device",
            "prefetch",
            "gpu utilization",
            "storage",
        ],
        "summary": (
            "When dataloader_stall_pct exceeds 20% and MFU drops below 35%, GPUs are starved "
            "waiting on CPU preprocessing or uncached remote storage reads."
        ),
        "recommended_steps": [
            "Increase dataloader worker threads and enable async prefetching (prefetch_factor >= 4).",
            "Pin host memory and use non-blocking H2D transfers to overlap IO with compute.",
            "Enable local NVMe dataset sharding/caching instead of single-stream remote object reads.",
            "Re-measure MFU over 100 steps; typical recovery is +12 to +20 MFU percentage points.",
        ],
    },
    {
        "runbook_id": "RB-FINOPS-002",
        "title": "Reclaiming Idle & Zombie GPU Training Workloads Safely",
        "category": "finops-cost",
        "keywords": [
            "idle",
            "zombie",
            "waste",
            "cost",
            "terminate",
            "notebook",
            "ddp",
            "deadlock",
            "savings",
            "gpu",
        ],
        "summary": (
            "Workloads under 15% GPU utilization for more than 4 consecutive hours represent "
            "high-confidence FinOps reclamation candidates unless protected by prod-critical SLA."
        ),
        "recommended_steps": [
            "Verify the workload SLA tier is NOT 'prod-critical' before proposing termination.",
            "Check checkpointing_active; if True, wait for checkpoint flush before termination.",
            "Calculate 30-day savings and request human-in-the-loop operator approval before execution.",
            "Post a PII-redacted incident note and archive the lesson in long-term memory.",
        ],
    },
    {
        "runbook_id": "RB-COMM-003",
        "title": "Reducing Multi-Node All-Reduce Communication Overhead",
        "category": "distributed-training",
        "keywords": [
            "allreduce",
            "all-reduce",
            "communication",
            "nccl",
            "network",
            "moe",
            "ddp",
            "fsdp",
            "overhead",
            "mfu",
        ],
        "summary": (
            "Collective communication overhead above 25% indicates small unbucketed gradient "
            "transfers, poor topology placement, or excessive synchronization frequency."
        ),
        "recommended_steps": [
            "Enable gradient bucketing (>= 25MB buckets) and overlap backward pass with all-reduce.",
            "Switch from FP32 gradient sync to BF16/FP8 communication compression where numerically safe.",
            "Increase gradient accumulation steps to amortize inter-node sync cost.",
            "Verify topology-aware scheduling so ranks stay within the same high-bandwidth domain.",
        ],
    },
    {
        "runbook_id": "RB-SCALE-004",
        "title": "Right-Sizing Accelerator Node Pools Without Violating SLA",
        "category": "capacity-planning",
        "keywords": [
            "resize",
            "node pool",
            "scale down",
            "autoscale",
            "capacity",
            "finops",
            "h100",
            "a100",
            "l4",
        ],
        "summary": (
            "When cluster utilization stays below 35% for 24h after reclaiming idle jobs, "
            "scale down non-production node pools incrementally with operator sign-off."
        ),
        "recommended_steps": [
            "Never scale down a production cluster below minimum high-availability node count.",
            "Keep single-step autonomous resize deltas within policy limits; require HITL above threshold.",
            "Verify no scheduled batch training reservations begin within the next 6 hours.",
        ],
    },
]


class SyntheticClusterStore:
    """In-memory mutable copy of synthetic cluster state for safe simulation & testing."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Restores all synthetic clusters and jobs to their initial baseline state."""
        self.clusters: dict[str, dict[str, Any]] = deepcopy(SYNTHETIC_CLUSTERS)
        self.jobs: dict[str, dict[str, Any]] = deepcopy(SYNTHETIC_JOBS)
        self.terminated_jobs: set[str] = set()


CLUSTER_STORE = SyntheticClusterStore()
