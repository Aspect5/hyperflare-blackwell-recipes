# g12-8 kernels, for comparison

Source of the fused kernels of our older build, g12-8. It runs a different model package
(2.65-bit TrellisMX) and also uses the processor.

| File | Kernels | Job |
|---|---|---|
| `fc_kern.cu`, `fc_b.cu` | `x_fc12`, `x_fcb`, `x_fcbw` | Fused expert step that waits inside the kernel |
| `dfc.cu` | `x_fcd` | The drafter's experts |
| `hc8.cu`, `hcs.cu` | `x_hca`, `x_hcb`, `x_hcc`, `x_hcs` | Norms, residual mixing, expert sum |
| `gemm_q*.cu`, `gemv_seg.cu`, `gemv_pk4.cu`, `pkf.cuh`, `feed.cuh` | `x_gemm_*`, `x_woas*`, `x_os*` | Attention projections |
| `l2pf.cu` | `x_l2pf` | Early weight reads |
| `dense_g12.cu` | same names | Port of the projections used in QBNIGHT1 |

- Source revision of 24 to 25 December. Not confirmed identical to the g12-8 binary in service.
- Written by Claude Opus 5.6 agents directed by Aspect5. Some designs used disassembly of the
  model package's own kernels. Not eligible for upstream pull requests under `AGENTS.md`.
- Left out: the runtime hook, graph edit programs, processor code and all binaries.
- `timing/`: recorded with the processor off. `users` is the user count; `wall_ms` adds up to
  the round, `solo_ms` is time with nothing else running.
