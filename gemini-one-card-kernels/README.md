# One-card kernels, for reading

A reading copy of the GPU kernels in one experimental one-user build ("QBNIGHT1") of
DeepSeek-V4.1-Flash on a single RTX PRO 6000 Blackwell. It isn't part of any pull request
and isn't proposed for merging.

## Status
- About 114.7 tok/s at one user in the scored minute. That is not our best repeated result.
- The expert step is as accurate as stock at three rows, not bit-exact. The build's own
  answer test has not been run.
- These files alone don't run a model: the signed package, graphs and weights aren't here.

## Files
| Folder | Kernels | What they do |
|---|---|---|
| `qbnight1/expert_step` | `few_*`, `early_*`, `one_pick` | Request experts, wait for copies, compute both expert products, start early copies. Start at `join.cu`; `up.cuh` and `down.cuh` hold the math |
| `qbnight1/early_reads` | `warm_dq`, `warm_ab` | Read the next dense weights into the card's cache. They compute nothing |
| `qbnight1/night_copies` | `nf_*` | Choose and start up to 18 MB of expert copies at the round's end, under the output head |
| `timing` | | Kernel time per round. `qbnight1t` is this build, `cold264t` the one before. `two` and `three` are drafts per round |

Timing columns: `launches_a_round`, `kernel_ms_a_round`. Kernels overlap, so the sum is longer
than the round. Each table is a different stretch of text, recorder on: compare kernels, not
speeds. `few_wait` is waiting, not computing.

## Building
`build.sh` compiles for SM120 and doesn't run anything. Rebuilt from these files, the machine
code of `expert_step` and `early_reads` matches the modules in the build. `night_copies` can't
be compiled from here: its table of learned numbers (`night_v2.inc`) is left out.

## Origin
Apache-2.0, see the repository's `LICENSE` and `NOTICE`. `ring_device.cuh` is a modified copy of
this repository's `tiered_moe_kernel/csrc/abi_ring.cuh`. The rest was written by AI agents
directed by Aspect5. Comments naming internal files were shortened; no code was changed except
one include path in `touch.cuh`. This repository's `AGENTS.md` restricts AI-written kernels
in contributions, so don't copy these into a pull request without checking that rule.
