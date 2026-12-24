# Environment Variables

vllm-ascend uses the following environment variables to configure the system:

**Note:** Some environment variables are being migrated to `--additional-config` options. These environment variables are still supported during the migration period, and it is recommended to use `--additional-config` for new deployments. See [Additional Configuration](additional_config.md) for details.

{{ include_code('vllm_ascend/envs.py', start_after='begin-env-vars-definition', end_before='end-env-vars-definition') }}

## SFA output projection prefetch

Set `VLLM_ASCEND_ENABLE_OPROJ_PREFETCH=1` before starting each worker to
enable CMO weight prefetch for A5 SFA decode. Leave it unset or set it to
`0` to disable it. Set `VLLM_ASCEND_OPROJ_PREFETCH_MIB` to a positive
integer to change the per-layer limit (default 40 MiB). The size setting
alone does not enable prefetch. Restart workers after changing either setting
to recapture graphs.

For example, to prefetch 24 MiB per layer, run these commands before starting vLLM.

```bash
export VLLM_ASCEND_ENABLE_OPROJ_PREFETCH=1
export VLLM_ASCEND_OPROJ_PREFETCH_MIB=24
```

On the standard TP1 MXFP8 path, each layer requests a contiguous prefix of
its local OProj weight, capped at the smaller of the configured limit and
the local weight size. An auxiliary stream issues the request
after SFA. The compute stream runs V UpProj, the optional gate and dynamic
quantization before waiting for the auxiliary stream at the matrix multiply.
This also applies to target-model speculative verification. Prefill, draft
layers, context parallelism, LoRA and weight reloading skip the optimization.

Check the worker log for `SFA decode OProj CMO prefetch enabled` and the
device timeline for a prefetch task overlapping V UpProj. Compare end-to-end
decode time with the same workload and graph sizes. Cache residency and
speedup depend on concurrent memory traffic.
