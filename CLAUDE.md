# llama.cpp FTQ fork

@AGENTS.md

Apply the FTQ fork rules above the upstream guidance. Reuse bindings across graph rebuilds,
invalidate on weight changes and buffer destruction, and test resident and capacity-limited paths.
Run the source-linked `test-ftq-work` and `test-ftq` with counters enabled.
Require `--subtest-device-work` on GPU builds. Include Vulkan host fallback when changing backend caches. A skipped device is not a passing device test.
