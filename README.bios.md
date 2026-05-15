# BIOS Tuning Guide for EPYC 7402 MoE Inference

Target hardware: H262 nodes with dual EPYC 7402, 256 GB DDR4-3200
(8x16GB per socket, 1DPC, all 8 channels populated), IB FDR.

Workload: memory-bandwidth-bound quantized MoE expert matmul (Q4_0),
25 MB working set per expert, 16 OpenMP threads per socket.

Current measured STREAM triad: 91 GB/s per socket (44% of 204 GB/s
theoretical). Target after tuning: 140-160 GB/s (70-80%).

## Priority 1: APBDIS — Disable Fabric Power Management

Path: `Advanced > AMD CBS > NBIO Common Options > SMU Common Options > APBDIS`
Value: **1** (disabled)

Also set: `Fixed SOC Pstate` → **P0** (highest performance)

The Infinity Fabric and memory controllers enter low-power states
between bursts of activity. Waking them adds >10 us jitter and reduces
sustained bandwidth. APBDIS=1 locks the fabric at full speed.

Expected impact: +5-15% sustained BW, eliminates latency jitter.

## Priority 2: NPS4 — NUMA Per Socket = 4

Path: `Advanced > AMD CBS > DF Common Options > Memory Addressing > NUMA nodes per socket`
Value: **NPS4**

| Setting | NUMA domains/socket | Channels interleaved | Measured impact |
|---------|:---:|:---:|:---:|
| NPS1 (current) | 1 | 8 | baseline |
| NPS2 | 2 | 4 per domain | +7-8% |
| NPS4 | 4 | 2 per domain | +13% |

NPS4 creates 4 NUMA domains per socket (1 per CCD). Each CCD accesses
its local 2 memory channels directly without crossing the I/O die.
With 16 OMP threads = 4 per NUMA domain, this maps naturally to the
4 CCD quadrants.

OS changes required after NPS4:
- `numactl --hardware` shows 8 NUMA nodes (4 per socket) instead of 2
- OpenSHMEM/oshrun needs updated `--bind-to numa` or per-CCD mapping
- Worker process binding must account for 4 NUMA nodes per socket
- Expert weight allocation should use `numactl --localalloc` or
  first-touch within the correct NUMA domain

IB NIC caveat: the NIC is local to 1 of the 4 NUMA domains on socket 0.
SHMEM traffic from other domains crosses the fabric. For our workload
this is acceptable (dispatch is 0.3 ms, compute is 0.8 ms — compute
dominates).

Compromise: **NPS2** if IB latency matters more. 2 domains per socket,
NIC is local to 1 of 2. Simpler OS configuration.

## Priority 3: DF C-States — Disable

Path: `Advanced > AMD CBS > DF Common Options > DF C-states`
Value: **Disabled**

Data Fabric links between CCDs and the I/O die enter low-power states.
Waking adds latency on cross-CCD memory access. AMD's HPC tuning guide
explicitly recommends disabling for bandwidth-sensitive workloads.

Do NOT disable core C-states — those have negligible wake-up penalty
and save significant power. Only disable the Data Fabric C-states.

Expected impact: +3-5% BW, lower cross-CCD latency.

## Priority 4: cTDP — Maximize

Path: `Advanced > AMD CBS > NBIO Common Options > SMU Common Options > cTDP`
Value: **200W** (max for EPYC 7402, default is 180W)

Also set Package Power Limit (PPL) to 200W.

Higher TDP allows higher sustained all-core frequency (2.8 → ~3.0 GHz).
For memory-bound workloads the gain is marginal (~2-3%) but there is no
downside with adequate cooling (H262 chassis handles 200W).

## Priority 5: PCIe / InfiniBand Settings

Path: `Advanced > AMD CBS > NBIO Common Options > Preferred IO`
Value: **Manual**, set bus number to IB NIC (find via `lspci | grep Mellanox`)

Path: `Advanced > AMD CBS > NBIO Common Options > PCIe Relaxed Ordering`
Value: **Enabled**

Preferred IO prioritizes DMA traffic from the IB NIC. Relaxed Ordering
allows PCIe TLP reordering for higher throughput. The HPC Advisory
Council recommends both for InfiniBand HPC workloads on EPYC 7002.

## Priority 6: IOMMU

Path: `Advanced > AMD CBS > NBIO Common Options > IOMMU`
Value: **Enabled** in BIOS, **passthrough** in OS (`iommu=pt` kernel parameter)

Keeps hardware IOMMU enabled (needed for X2APIC with >255 logical CPUs)
but bypasses translation for DMA. Removes IOMMU overhead on RDMA ops.

## What NOT to Change

| Setting | Recommendation | Why |
|---------|---------------|-----|
| Core C-states | Keep enabled | Negligible wake penalty, saves power |
| SMT | Keep enabled in BIOS | Control via `OMP_PLACES=cores` at OS level |
| Memory interleave size | Auto | Firmware selects optimal for NPS mode |
| L3 as SRAM | N/A | Not available on Rome (7002 series) |

## Expected Results After Tuning

| Metric | Before | After (estimated) |
|--------|:------:|:---------:|
| STREAM triad/socket | 91 GB/s | 140-160 GB/s |
| STREAM read/socket | ~60 GB/s | ~95-105 GB/s |
| SwiGLU per expert (OMP=16) | 0.47 ms | ~0.30-0.35 ms |
| Cluster layer time (8 workers) | 3.74 ms | ~2.5-3.0 ms |
| MoE 60 layers | 224 ms | ~150-180 ms |

The biggest gains come from APBDIS + NPS4 + DF C-states (priorities 1-3).
These three together should account for ~80% of the improvement.

## OS-Level Tuning (No BIOS Access Required)

Already implemented in kimi-engine:
```bash
export OMP_NUM_THREADS=16
export OMP_PLACES=cores
export OMP_PROC_BIND=false   # let OS schedule within socket
```

Additional (requires sudo):
```bash
# Set performance governor (if sudo available)
cpupower frequency-set -g performance

# Disable transparent hugepage defrag (reduce latency spikes)
echo madvise > /sys/kernel/mm/transparent_hugepage/defrag

# Verify NUMA after NPS4
numactl --hardware   # should show 8 nodes
```

## DIMM Configuration Note

Current: 8x16GB per socket = 1DPC (1 DIMM per channel).
DDR4-3200 runs at full 3200 MT/s with 1DPC. No speed penalty.

If upgrading to 256GB per socket (for Q8_0 experts), use 8x32GB
(1DPC) NOT 16x16GB (2DPC). 2DPC forces DDR4-2933 on Rome = 8.3% penalty.

## References

- [AMD 2nd Gen EPYC CPU Tuning Guide for InfiniBand HPC (HPC Advisory Council)](https://hpcadvisorycouncil.atlassian.net/wiki/spaces/HPCWORKS/pages/1280442391/AMD+2nd+Gen+EPYC+CPU+Tuning+Guide+for+InfiniBand+HPC)
- [AMD Workload Tuning Guide for EPYC 7002 Series (Publication 56745)](https://www.amd.com/content/dam/amd/en/documents/epyc-technical-docs/tuning-guides/2019-amd-epyc-7002-tg-bios-workload-56745_0_80.pdf)
- [AMD Performance Tuning Guidelines for Low Latency on EPYC 7002](https://docs.amd.com/api/khub/documents/_14Mb83E5M2M77pK_mh3jQ/content)
- [Dell NUMA Configuration on AMD EPYC 2nd Generation](https://dl.dell.com/manuals/common/dell-emc-dfd-numa-amd-epyc-2ndgen.pdf)
- [ServeTheHome: EPYC 7002 NPS Impact on STREAM Bandwidth](https://www.servethehome.com/amd-epyc-7002-series-rome-delivers-a-knockout/amd-epyc-7002-nps-impact-on-stream-bandwidth/)
- [Thomas-Krenn: Optimization of EPYC 7002 Working Memory Performance](https://www.thomas-krenn.com/en/wiki/Optimization_of_AMD_EPYC_7002_Rome_and_7003_Milan_working_memory_performance)
- [SUSE: Optimizing Linux for EPYC 7002 Series](https://documentation.suse.com/sbp/tuning-performance/html/SBP-AMD-EPYC-2-SLES15SP1/index.html)
- [Dell PowerEdge AMD Rome HPC Performance](https://www.dell.com/support/kbdoc/en-us/000137696/amd-rome-is-it-for-real-architecture-and-initial-hpc-performance)
- [StorPool: BIOS and OS Tuning for AMD EPYC Processors](https://kb.storpool.com/install/amd-epyc-tuning.html)
- [AMD Instinct BIOS Settings Guide](https://instinct.docs.amd.com/projects/system-acceptance/en/latest/common/bios-settings.html)
- [SPEC CPU2017 Platform Settings for Supermicro Rome](https://www.spec.org/cpu2017/flags/Supermicro-Platform-Settings-V1.2-Rome-revB.html)
