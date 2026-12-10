package cl.mc3d.kai;

/** Node-local safe RAM/VRAM admission controller for heavy model weights. */
public final class KAIResourceManager {
    private KAIResourceManager() { }

    public record RamAdmission(KAIRamInfo before, long requiredBytes, long bytesToFree,
            KAIModelEvictionPlan plan, KAIModelEvictionResult eviction) {
        public boolean evictionNeeded() { return bytesToFree > 0L; }
        public boolean admitted() { return bytesToFree == 0L || (eviction != null && eviction.satisfied()); }
    }

    /**
     * Adaptive admission for file-backed models such as GGUF.
     *
     * <p>Cache admission and execution admission are intentionally separate:
     * a model may be safe to execute through mmap/demand paging while it is not
     * safe to keep its pages resident after the request. In that case CACHED is
     * downgraded to TRANSIENT and callers must avoid an eager full-file page-in
     * and unload the runtime as soon as it becomes idle.</p>
     */
    public record HostExecutionAdmission(
            KAIRamInfo before,
            long modelBytes,
            long cacheTargetBytes,
            long executionFloorBytes,
            long effectiveFreeBytes,
            KAIModelRetentionMode requestedRetention,
            KAIModelRetentionMode effectiveRetention,
            boolean fullPageInAllowed,
            boolean degradedToTransient,
            KAIModelEvictionPlan evictionPlan,
            KAIModelEvictionResult eviction,
            String reason) {
        public boolean cacheSafe() { return fullPageInAllowed; }
        public boolean transientExecution() { return effectiveRetention == KAIModelRetentionMode.TRANSIENT; }
    }

    public record PlacementAdmission(KAIModelPlacementDecision initial,
            KAIModelEvictionPlan vramPlan, KAIModelEvictionResult reclaim,
            KAIModelPlacementDecision decision) {
        public boolean reclaimedVram() { return reclaim != null && reclaim.releasedBytes() > 0L; }
    }

    /**
     * Decides GPU/CPU placement. On INSUFFICIENT_VRAM it first tries to reclaim
     * VRAM from idle lower-priority GPU residents. Reclaim prefers GPU->CPU and
     * fully evicts only when RAM cannot host the demoted runtime or demotion is unsupported.
     *
     * <p>Host RAM admission is deliberately independent from this method. A GPU
     * resident model can still retain a mapped/page-in host copy, so callers must
     * invoke {@link #ensureHostRam(KAIModelKey, long)} before loading any model.</p>
     */
    public static PlacementAdmission admitPlacement(KAIModelKey requiredModel, int deviceOrdinal) {
        if (requiredModel == null) throw new IllegalArgumentException("required model is null");
        KAIModelPlacementDecision initial = KAIModelPlacementPolicy.decide(requiredModel, deviceOrdinal);
        if (initial.gpu() || !"INSUFFICIENT_VRAM".equals(initial.reason())) {
            return new PlacementAdmission(initial,
                    new KAIModelEvictionPlan("VRAM", 0L, requiredModel.id(), java.util.List.of(), 0L, 0),
                    null, initial);
        }
        long shortage = Math.max(0L, initial.requiredVramBytes() - initial.freeVramBytes());
        KAIModelEvictionPlan plan = KAIModelEvictionPolicy.planForVram(shortage, requiredModel);
        if (!plan.satisfiable()) return new PlacementAdmission(initial, plan, null, initial);
        KAIModelEvictionResult reclaim = KAIModelEvictionExecutor.execute(plan);
        if (!reclaim.satisfied()) return new PlacementAdmission(initial, plan, reclaim, initial);

        // Production re-queries the real CUDA driver. Test overrides do not move,
        // so use the measured released bytes as a conservative virtual delta.
        KAIModelPlacementDecision after = KAIModelPlacementPolicy.decide(requiredModel, deviceOrdinal);
        if (!after.gpu()) {
            after = KAIModelPlacementPolicy.gpuAfterReclaim(requiredModel, deviceOrdinal,
                    reclaim.releasedBytes(), "VRAM_RECLAIMED_BY_DEMOTION_OR_EVICTION");
        }
        return new PlacementAdmission(initial, plan, reclaim, after);
    }

    public static KAIModelPlacementDecision decidePlacement(KAIModelKey requiredModel, int deviceOrdinal) {
        return admitPlacement(requiredModel, deviceOrdinal).decision();
    }

    /**
     * Safe host-memory admission for every model, regardless of CPU/GPU placement.
     * The requested host bytes plus the node's protected reserve must remain
     * available. Idle CPU_RESIDENT and GPU_RESIDENT models are both eligible for
     * full eviction; active, pinned and non-evictable models remain protected.
     */
    public static RamAdmission ensureHostRam(KAIModelKey requiredModel, long requiredBytes) {
        if (requiredModel == null) throw new IllegalArgumentException("required model is null");
        long modelBytes = Math.max(requiredBytes, Math.max(0L, requiredModel.size()));
        KAIRamInfo ram = KAIRamInfo.query();
        KAINodeMemoryPolicy policy = KAINodeMemoryPolicy.forRam(ram);

        if (!ram.available()) {
            boolean failClosed = Boolean.getBoolean("kai.model.ram.requirePhysicalProbe");
            System.out.println("[KAI-RAM-ADMISSION] model=" + requiredModel.id()
                    + " status=" + (failClosed ? "REJECTED_PROBE_UNAVAILABLE" : "PROBE_UNAVAILABLE_ALLOW")
                    + " reason=" + ram.reason());
            if (failClosed) {
                throw admissionRejected(requiredModel, "HOST_RAM", modelBytes, modelBytes,
                        0L, modelBytes, "PHYSICAL_RAM_PROBE_UNAVAILABLE",
                        "Physical RAM probe unavailable for safe model admission "
                                + requiredModel.id() + ": " + ram.reason());
            }
            return new RamAdmission(ram, modelBytes, 0L,
                    new KAIModelEvictionPlan("RAM", 0L, requiredModel.id(), java.util.List.of(), 0L, 0), null);
        }

        long target = policy.admissionTargetBytes(modelBytes);
        long shortage = Math.max(0L, target - ram.freeBytes());
        KAIModelEvictionPlan plan = KAIModelEvictionPolicy.planForRam(shortage, requiredModel);

        System.out.println("[KAI-RAM-ADMISSION] model=" + requiredModel.id()
                + " modelBytes=" + modelBytes
                + " freeBytes=" + ram.freeBytes()
                + " totalBytes=" + ram.totalBytes()
                + " modelBudgetBytes=" + policy.modelBudgetBytes()
                + " reserve.system=" + policy.systemReserveBytes()
                + " reserve.operational=" + policy.operationalReserveBytes()
                + " reserve.emergency=" + policy.emergencyReserveBytes()
                + " reserve.safety=" + policy.admissionSafetyBytes()
                + " protectedFreeBytes=" + policy.protectedFreeBytes()
                + " bytesToFree=" + shortage
                + " status=" + (shortage == 0L ? "ADMITTED" : "EVICTION_REQUIRED"));

        if (shortage == 0L) return new RamAdmission(ram, target, 0L, plan, null);
        if (!plan.satisfiable()) {
            throw admissionRejected(requiredModel, "HOST_RAM", modelBytes, target,
                    ram.freeBytes(), shortage, "INSUFFICIENT_SAFE_HOST_RAM",
                    "Insufficient safe RAM for model " + requiredModel.id()
                            + ": modelBytes=" + modelBytes
                            + " protectedReserve=" + policy.protectedFreeBytes()
                            + " targetFreeBeforeLoad=" + target
                            + " free=" + ram.freeBytes()
                            + " releasable=" + plan.releasableBytes()
                            + " total=" + ram.totalBytes());
        }
        KAIModelEvictionResult result = KAIModelEvictionExecutor.execute(plan);
        if (!result.satisfied()) {
            throw admissionRejected(requiredModel, "HOST_RAM", modelBytes, target,
                    saturatingAdd(ram.freeBytes(), result.releasedBytes()), shortage,
                    "RAM_EVICTION_UNSATISFIED",
                    "RAM eviction could not satisfy safe model admission " + requiredModel.id()
                            + ": requested=" + shortage + " released=" + result.releasedBytes()
                            + " rejected=" + result.rejectedModelIds());
        }
        KAIRamInfo after = KAIRamInfo.query();
        long effectiveFreeAfter;
        if (after.available() && "OVERRIDE".equals(after.reason())) {
            // Deterministic tests cannot mutate the override between samples.
            effectiveFreeAfter = saturatingAdd(ram.freeBytes(), result.releasedBytes());
        } else if (after.available()) {
            effectiveFreeAfter = after.freeBytes();
        } else {
            effectiveFreeAfter = saturatingAdd(ram.freeBytes(), result.releasedBytes());
        }
        if (effectiveFreeAfter < target) {
            throw admissionRejected(requiredModel, "HOST_RAM", modelBytes, target,
                    effectiveFreeAfter, Math.max(0L, target - effectiveFreeAfter),
                    "RAM_RECHECK_FAILED",
                    "RAM eviction estimate was insufficient after recheck for model "
                            + requiredModel.id() + ": targetFreeBeforeLoad=" + target
                            + " effectiveFreeAfter=" + effectiveFreeAfter
                            + " releasedEstimate=" + result.releasedBytes()
                            + " probe=" + after.reason());
        }
        System.out.println("[KAI-RAM-ADMISSION] model=" + requiredModel.id()
                + " status=ADMITTED_AFTER_EVICTION requested=" + shortage
                + " released=" + result.releasedBytes()
                + " effectiveFreeAfter=" + effectiveFreeAfter
                + " evicted=" + result.evictedModelIds());
        return new RamAdmission(ram, target, shortage, plan, result);
    }

    /**
     * Adaptive host admission for one execution. Explicit PINNED retention is
     * never downgraded. CACHED may become TRANSIENT under memory pressure when
     * the node still has enough operational headroom to execute safely.
     */
    public static HostExecutionAdmission admitHostForExecution(
            KAIModelKey requiredModel,
            long requiredBytes,
            KAIModelRetentionMode requestedRetention,
            boolean transientAllowed) {
        /*
         * v6.54.5 closure -- legacy/direct-caller bridge (introduced in v6.54.4).
         *
         * Older callers (notably the direct Swing/TestLab path) were compiled
         * against this four-argument API and therefore bypassed the v6.54.3
         * GPU-primary working-set estimator.  Preserve source/binary behaviour
         * while allowing a *certified* LLM GPU request to select the adaptive
         * profile automatically.  The bridge is deliberately narrow:
         *
         *   - only LLM GGUF kinds, never mmproj/vision/other resources;
         *   - CUDA must already have been certified by the driver probe;
         *   - CUDA production must not already be marked failed;
         *   - the placement preflight must independently prove enough VRAM;
         *   - PINNED is not bridged, because it requires cache-safe RAM;
         *   - callers can disable the bridge with
         *       -Dkai.model.ram.autoGpuPrimaryFromGeneric=false
         *
         * The six-argument overload remains the explicit way to force GENERIC
         * admission (used by CPU fallback revalidation in shared runtimes).
         */
        // v6.54.40: the MMProj GGUF is loaded with MMAP. Give it a bounded
        // file-backed execution profile on Windows only, with an independent
        // OS commit-headroom check. Other model kinds and CPU fallback stay
        // on their existing admission paths.
        if (shouldUseMappedMmprojProfile(requiredModel, requestedRetention, transientAllowed)) {
            KAIWindowsCommitMemoryProbe.CommitHeadroom commit =
                    KAIWindowsCommitMemoryProbe.query();
            if (commit.available()) {
                return admitMappedMmprojHostForExecution(requiredModel, requiredBytes,
                        requestedRetention, transientAllowed, commit.freeCommitBytes(), commit.reason());
            }
            System.out.println("[KAI-MMPROJ-HOST-ADMISSION] stage=KEEP_GENERIC"
                    + " model=" + requiredModel.id() + " reason=" + commit.reason());
        }
        if (shouldBridgeGenericLlmToGpuPrimary(requiredModel, requestedRetention, transientAllowed)) {
            int deviceOrdinal = directCallerDeviceOrdinal();
            KAIModelPlacementDecision preflight =
                    KAIModelPlacementPolicy.decide(requiredModel, deviceOrdinal);
            if (preflight.gpu()) {
                System.out.println("[KAI-HOST-ADMISSION-BRIDGE] stage=GENERIC_TO_GPU_PRIMARY"
                        + " model=" + requiredModel.id()
                        + " kind=" + requiredModel.kind()
                        + " deviceOrdinal=" + deviceOrdinal
                        + " vramRequiredBytes=" + preflight.requiredVramBytes()
                        + " vramFreeBytes=" + preflight.freeVramBytes()
                        + " requestedRetention=" + requestedRetention
                        + " reason=LEGACY_DIRECT_CALLER_COMPAT");
                return admitGpuPrimaryHostForExecution(requiredModel, requiredBytes,
                        requestedRetention, transientAllowed,
                        preflight.requiredVramBytes(), preflight.freeVramBytes());
            }
            System.out.println("[KAI-HOST-ADMISSION-BRIDGE] stage=KEEP_GENERIC"
                    + " model=" + requiredModel.id()
                    + " kind=" + requiredModel.kind()
                    + " deviceOrdinal=" + deviceOrdinal
                    + " placement=" + preflight.placement()
                    + " placementReason=" + preflight.reason());
        }
        return admitHostForExecution(requiredModel, requiredBytes, requestedRetention,
                transientAllowed, 0L, "GENERIC");
    }

    /**
     * The sole automatic mmap profile is for real MMPROJ_GGUF files on
     * Windows x64. A missing/unavailable native commit probe fails back to the
     * prior generic floor; explicit generic/CPU-fallback APIs never enter here.
     */
    private static boolean shouldUseMappedMmprojProfile(KAIModelKey model,
            KAIModelRetentionMode requested, boolean transientAllowed) {
        if (model == null || !transientAllowed || requested == KAIModelRetentionMode.PINNED) return false;
        if (!"MMPROJ_GGUF".equalsIgnoreCase(model.kind())) return false;
        if (!Boolean.parseBoolean(System.getProperty("kai.model.ram.mmprojMappedAdmission.enabled", "true")))
            return false;
        if (!System.getProperty("os.name", "").toLowerCase(java.util.Locale.ROOT).contains("windows")
                || !"amd64".equalsIgnoreCase(System.getProperty("os.arch", ""))) return false;
        java.nio.file.Path path = model.path();
        return model.size() > 0L && path != null
                && path.getFileName().toString().toLowerCase(java.util.Locale.ROOT).endsWith(".gguf")
                && java.nio.file.Files.isRegularFile(path);
    }

    /**
     * Package-local for deterministic regression tests with an injected OS
     * commit reading. The model file is NOT charged against physical RAM:
     * its mapped pages are reclaimable. The separate incremental working-set
     * reserve and the actual Windows commit allowance ARE still required.
     *
     * Never replaces the generic six-argument method for other callers.
     */
    static HostExecutionAdmission admitMappedMmprojHostForExecution(KAIModelKey model,
            long requiredBytes, KAIModelRetentionMode requested, boolean transientAllowed,
            long freeCommitBytes, String probe) {
        if (model == null || !"MMPROJ_GGUF".equalsIgnoreCase(model.kind())
                || !transientAllowed || requested == KAIModelRetentionMode.PINNED)
            throw new IllegalArgumentException("mapped MMProj admission requires evictable, unpinned MMPROJ_GGUF");
        long mib = 1024L * 1024L;
        long modelBytes = Math.max(requiredBytes, Math.max(0L, model.size()));
        KAINodeMemoryPolicy policy = KAINodeMemoryPolicy.forRam(KAIRamInfo.query());
        // Explicit reserves for the JVM/native transient working set, plus
        // emergency+safety reserve. Not a promise to keep GGUF pages resident.
        long executionBurst = Math.max(256L * mib, Math.min(384L * mib, modelBytes / 4L));
        long physicalFloor = saturatingAdd(policy.emergencyReserveBytes(), policy.admissionSafetyBytes());
        physicalFloor = Math.max(1024L * mib, saturatingAdd(physicalFloor, executionBurst));
        physicalFloor = Math.min(physicalFloor, policy.transientExecutionFloorBytes());
        // Conservative commit budget for MMProj's heap F16->F32 tensor
        // materialization, vector caches and transient staging allocations.
        long commitRequired = saturatingAdd(256L * mib,
                Math.max(512L * mib, Math.min(2048L * mib, modelBytes / 2L)));
        long freeCommit = Math.max(0L, freeCommitBytes);
        System.out.println("[KAI-MMPROJ-HOST-ADMISSION] stage=COMMIT_PREFLIGHT"
                + " model=" + model.id() + " modelBytes=" + modelBytes
                + " fileBacked=true fullModelResidentRequired=false"
                + " physicalFloorBytes=" + physicalFloor
                + " genericFloorBytes=" + policy.transientExecutionFloorBytes()
                + " executionBurstBytes=" + executionBurst
                + " commitRequiredBytes=" + commitRequired
                + " commitAvailableBytes=" + freeCommit
                + " commitSource=" + probe);
        if (freeCommit < commitRequired) {
            throw admissionRejected(model, "HOST_COMMIT", modelBytes, commitRequired,
                    freeCommit, commitRequired - freeCommit, "INSUFFICIENT_COMMIT_HEADROOM",
                    "Insufficient Windows commit headroom for mapped MMProj " + model.id()
                            + ": required=" + commitRequired + " available=" + freeCommit);
        }
        return admitHostForExecution(model, requiredBytes, requested, transientAllowed,
                physicalFloor, "MMPROJ_FILE_MMAP_COMMIT_GUARDED");
    }

    private static boolean shouldBridgeGenericLlmToGpuPrimary(
            KAIModelKey requiredModel,
            KAIModelRetentionMode requestedRetention,
            boolean transientAllowed) {
        if (requiredModel == null || !transientAllowed) return false;
        if (requestedRetention == KAIModelRetentionMode.PINNED) return false;
        if (!Boolean.parseBoolean(System.getProperty(
                "kai.model.ram.autoGpuPrimaryFromGeneric", "true"))) return false;
        if (!(Boolean.getBoolean("kai.cuda.driver.certified")
                || Boolean.getBoolean("kai.cuda.compute.ready"))) return false;
        if (Boolean.getBoolean("kai.cuda.production.failed")) return false;
        if ("CPU".equalsIgnoreCase(System.getProperty("kai.model.placement.force", ""))) return false;

        String kind = requiredModel.kind();
        return "LLM_GGUF".equalsIgnoreCase(kind)
                || "LLAMA_GGUF".equalsIgnoreCase(kind);
    }

    /**
     * Explicit generic host admission. Unlike the four-argument compatibility
     * entry point, this method can never auto-promote the request to the
     * GPU-primary profile. Use it whenever the caller already knows that CPU is
     * the execution authority.
     */
    public static HostExecutionAdmission admitGenericHostForExecution(
            KAIModelKey requiredModel,
            long requiredBytes,
            KAIModelRetentionMode requestedRetention,
            boolean transientAllowed) {
        return admitHostForExecution(requiredModel, requiredBytes, requestedRetention,
                transientAllowed, 0L, "GENERIC_EXPLICIT");
    }

    /**
     * Mandatory CPU-fallback revalidation. This path deliberately bypasses the
     * legacy generic-to-GPU compatibility bridge so a request that was admitted
     * with the smaller GPU-primary host floor cannot silently inherit that floor
     * after CUDA/placement ceases to be the execution authority.
     */
    public static HostExecutionAdmission admitCpuFallbackHostForExecution(
            KAIModelKey requiredModel,
            long requiredBytes,
            KAIModelRetentionMode requestedRetention,
            boolean transientAllowed,
            String fallbackReason) {
        String reason = normalizeFallbackReason(fallbackReason);
        System.out.println("[KAI-HOST-ADMISSION-GUARD] stage=CPU_FALLBACK_REVALIDATE"
                + " model=" + (requiredModel == null ? "<null>" : requiredModel.id())
                + " reason=" + reason
                + " profile=GENERIC_CPU_FALLBACK");
        return admitHostForExecution(requiredModel, requiredBytes, requestedRetention,
                transientAllowed, 0L, "GENERIC_CPU_FALLBACK:" + reason);
    }

    private static String normalizeFallbackReason(String reason) {
        if (reason == null || reason.isBlank()) return "UNSPECIFIED";
        String normalized = reason.trim().toUpperCase(java.util.Locale.ROOT)
                .replaceAll("[^A-Z0-9_-]", "_");
        return normalized.isBlank() ? "UNSPECIFIED" : normalized;
    }

    private static int directCallerDeviceOrdinal() {
        String configured = System.getProperty("kai.llama.deviceOrdinal");
        if (configured == null || configured.isBlank()) {
            configured = System.getProperty("kai.cuda.device.ordinal", "0");
        }
        try {
            return Math.max(0, Integer.parseInt(configured.trim()));
        } catch (RuntimeException ignored) {
            return 0;
        }
    }

    /**
     * Iteration-1 CUDA/GPU-primary host admission. This profile is intentionally
     * explicit: callers must already have a positive GPU placement preflight and
     * a certified CUDA driver before selecting it. If CUDA later falls back to
     * CPU, the caller must re-run the generic admission before CPU execution.
     */
    public static HostExecutionAdmission admitGpuPrimaryHostForExecution(
            KAIModelKey requiredModel,
            long requiredBytes,
            KAIModelRetentionMode requestedRetention,
            boolean transientAllowed) {
        return admitGpuPrimaryHostForExecution(requiredModel, requiredBytes,
                requestedRetention, transientAllowed, 0L, 0L);
    }

    /**
     * v6.54.5 adaptive CUDA/GPU-primary host admission (estimator introduced in v6.54.3).  The transient floor is
     * derived from current JVM/native-buffer pressure plus a learned per-model
     * execution high-watermark.  VRAM values are diagnostic inputs from the
     * placement preflight and make the admission decision auditable.
     */
    public static HostExecutionAdmission admitGpuPrimaryHostForExecution(
            KAIModelKey requiredModel,
            long requiredBytes,
            KAIModelRetentionMode requestedRetention,
            boolean transientAllowed,
            long vramRequiredBytes,
            long vramFreeBytes) {
        if (requiredModel == null) throw new IllegalArgumentException("required model is null");
        KAIRamInfo ram = KAIRamInfo.query();
        KAINodeMemoryPolicy policy = KAINodeMemoryPolicy.forRam(ram);
        KAIHostWorkingSetEstimator.Estimate estimate =
                KAIHostWorkingSetEstimator.estimateGpuPrimary(
                        requiredModel, policy, Math.max(requiredBytes, requiredModel.size()),
                        vramRequiredBytes, vramFreeBytes);

        System.out.println("[KAI-HOST-WORKING-SET] stage=ESTIMATE"
                + " model=" + requiredModel.id()
                + " source=" + estimate.source()
                + " hostWorkingSetEstimateBytes=" + estimate.hostWorkingSetEstimateBytes()
                + " protectedBaseBytes=" + estimate.protectedBaseBytes()
                + " bootstrapIncrementalBytes=" + estimate.bootstrapIncrementalBytes()
                + " learnedPeakBytes=" + estimate.learnedPeakBytes()
                + " learnedWithMarginBytes=" + estimate.learnedWithMarginBytes()
                + " heapBurstReserveBytes=" + estimate.heapBurstReserveBytes()
                + " nativeBurstReserveBytes=" + estimate.nativeBurstReserveBytes()
                + " stagingReserveBytes=" + estimate.stagingReserveBytes()
                + " executionFloorBytes=" + estimate.executionFloorBytes()
                + " commitHeadroomBytes=" + estimate.commitHeadroomBytes()
                + " processCommittedVirtualBytes=" + estimate.processCommittedVirtualBytes()
                + " vramRequiredBytes=" + estimate.vramRequiredBytes()
                + " vramFreeBytes=" + estimate.vramFreeBytes());

        if (Boolean.getBoolean("kai.model.ram.requireCommitHeadroom")
                && estimate.commitHeadroomBytes() > 0L
                && estimate.commitHeadroomBytes() < estimate.hostWorkingSetEstimateBytes()) {
            long deficit = estimate.hostWorkingSetEstimateBytes() - estimate.commitHeadroomBytes();
            throw admissionRejected(requiredModel, "HOST_COMMIT", Math.max(requiredBytes, requiredModel.size()),
                    estimate.hostWorkingSetEstimateBytes(), estimate.commitHeadroomBytes(), deficit,
                    "INSUFFICIENT_COMMIT_HEADROOM",
                    "Insufficient estimated commit headroom for GPU-primary execution "
                            + requiredModel.id() + ": workingSet=" + estimate.hostWorkingSetEstimateBytes()
                            + " commitHeadroom=" + estimate.commitHeadroomBytes());
        }

        return admitHostForExecution(requiredModel, requiredBytes, requestedRetention,
                transientAllowed, estimate.executionFloorBytes(),
                "LLAMA_CUDA_GPU_PRIMARY_ADAPTIVE:" + estimate.source());
    }

    /**
     * Adaptive host admission with an optional execution-floor override for a
     * runtime that has already certified a smaller host working set (for
     * example GPU-primary Whisper). The override only affects TRANSIENT
     * execution; cache-safe and PINNED admission remain unchanged.
     */
    public static HostExecutionAdmission admitHostForExecution(
            KAIModelKey requiredModel,
            long requiredBytes,
            KAIModelRetentionMode requestedRetention,
            boolean transientAllowed,
            long transientExecutionFloorOverrideBytes,
            String admissionProfile) {
        if (requiredModel == null) throw new IllegalArgumentException("required model is null");
        KAIModelRetentionMode requested = requestedRetention == null
                ? KAIModelRetentionMode.CACHED : requestedRetention;
        long modelBytes = Math.max(requiredBytes, Math.max(0L, requiredModel.size()));
        KAIRamInfo ram = KAIRamInfo.query();
        KAINodeMemoryPolicy policy = KAINodeMemoryPolicy.forRam(ram);

        if (!ram.available()) {
            boolean failClosed = Boolean.getBoolean("kai.model.ram.requirePhysicalProbe");
            if (failClosed) {
                throw admissionRejected(requiredModel, "HOST_RAM", modelBytes, modelBytes,
                        0L, modelBytes, "PHYSICAL_RAM_PROBE_UNAVAILABLE",
                        "Physical RAM probe unavailable for adaptive model admission "
                                + requiredModel.id() + ": " + ram.reason());
            }
            KAIModelRetentionMode effective = requested == KAIModelRetentionMode.PINNED
                    ? requested : KAIModelRetentionMode.TRANSIENT;
            System.out.println("[KAI-RAM-ADMISSION] model=" + requiredModel.id()
                    + " mode=ADAPTIVE status=PROBE_UNAVAILABLE_ALLOW"
                    + " requestedRetention=" + requested
                    + " effectiveRetention=" + effective
                    + " fullPageInAllowed=false");
            return new HostExecutionAdmission(ram, modelBytes, modelBytes, 0L, 0L,
                    requested, effective, false, effective != requested,
                    new KAIModelEvictionPlan("RAM", 0L, requiredModel.id(), java.util.List.of(), 0L, 0),
                    null, "PHYSICAL_RAM_PROBE_UNAVAILABLE");
        }

        long cacheTarget = policy.admissionTargetBytes(modelBytes);
        long genericExecutionFloor = policy.transientExecutionFloorBytes();
        long requestedExecutionFloor = Math.max(0L, transientExecutionFloorOverrideBytes);
        long executionFloor = requestedExecutionFloor > 0L
                ? Math.min(genericExecutionFloor, requestedExecutionFloor)
                : genericExecutionFloor;
        String profile = admissionProfile == null || admissionProfile.isBlank()
                ? "GENERIC" : admissionProfile.trim();
        long effectiveFree = ram.freeBytes();
        long shortage = Math.max(0L, cacheTarget - effectiveFree);
        KAIModelEvictionPlan plan = KAIModelEvictionPolicy.planForRam(shortage, requiredModel);
        KAIModelEvictionResult eviction = null;

        if (shortage > 0L && plan.satisfiable()) {
            eviction = KAIModelEvictionExecutor.execute(plan);
            if (eviction.releasedBytes() > 0L) {
                KAIRamInfo after = KAIRamInfo.query();
                if (after.available() && "OVERRIDE".equals(after.reason())) {
                    effectiveFree = saturatingAdd(effectiveFree, eviction.releasedBytes());
                } else if (after.available()) {
                    effectiveFree = after.freeBytes();
                } else {
                    effectiveFree = saturatingAdd(effectiveFree, eviction.releasedBytes());
                }
            }
        }

        if (effectiveFree >= cacheTarget) {
            System.out.println("[KAI-RAM-ADMISSION] model=" + requiredModel.id()
                    + " mode=ADAPTIVE status=ADMITTED_CACHE_SAFE"
                    + " modelBytes=" + modelBytes
                    + " freeBytes=" + effectiveFree
                    + " cacheTargetBytes=" + cacheTarget
                    + " executionFloorBytes=" + executionFloor
                    + " genericExecutionFloorBytes=" + genericExecutionFloor
                    + " admissionProfile=" + profile
                    + " requestedRetention=" + requested
                    + " effectiveRetention=" + requested
                    + " fullPageInAllowed=true");
            return new HostExecutionAdmission(ram, modelBytes, cacheTarget, executionFloor,
                    effectiveFree, requested, requested, true, false, plan, eviction,
                    "CACHE_SAFE");
        }

        // TRANSIENT is an execution decision, not a residency decision. For a
        // file-backed/mmap model the full GGUF is not required to fit the node's
        // cache budget; only the protected execution floor must be available.
        boolean mayDegrade = transientAllowed
                && requested != KAIModelRetentionMode.PINNED
                && requested != KAIModelRetentionMode.TRANSIENT;

        if (requested == KAIModelRetentionMode.TRANSIENT) mayDegrade = transientAllowed;

        if (mayDegrade && effectiveFree >= executionFloor) {
            System.out.println("[KAI-RAM-ADMISSION] model=" + requiredModel.id()
                    + " mode=ADAPTIVE status=ADMITTED_TRANSIENT_PRESSURE"
                    + " modelBytes=" + modelBytes
                    + " freeBytes=" + effectiveFree
                    + " cacheTargetBytes=" + cacheTarget
                    + " executionFloorBytes=" + executionFloor
                    + " genericExecutionFloorBytes=" + genericExecutionFloor
                    + " admissionProfile=" + profile
                    + " modelBudgetBytes=" + policy.modelBudgetBytes()
                    + " requestedRetention=" + requested
                    + " effectiveRetention=TRANSIENT"
                    + " fullPageInAllowed=false"
                    + " reason=LOW_RAM_DO_NOT_CACHE");
            return new HostExecutionAdmission(ram, modelBytes, cacheTarget, executionFloor,
                    effectiveFree, requested, KAIModelRetentionMode.TRANSIENT,
                    false, requested != KAIModelRetentionMode.TRANSIENT,
                    plan, eviction, "LOW_RAM_DO_NOT_CACHE");
        }

        String reason = requested == KAIModelRetentionMode.PINNED
                ? "PINNED_REQUIRES_CACHE_SAFE_RAM"
                : "INSUFFICIENT_TRANSIENT_EXECUTION_HEADROOM";
        long required = requested == KAIModelRetentionMode.PINNED ? cacheTarget : executionFloor;
        long deficit = Math.max(0L, required - effectiveFree);
        throw admissionRejected(requiredModel, "HOST_RAM", modelBytes, required,
                effectiveFree, deficit, reason,
                "Insufficient RAM for model " + requiredModel.id()
                        + " under adaptive admission: requestedRetention=" + requested
                        + " modelBytes=" + modelBytes
                        + " cacheTarget=" + cacheTarget
                        + " executionFloor=" + executionFloor
                        + " genericExecutionFloor=" + genericExecutionFloor
                        + " admissionProfile=" + profile
                        + " free=" + effectiveFree
                        + " modelBudget=" + policy.modelBudgetBytes());
    }

    /** Backward-compatible name; RAM admission is no longer CPU-placement-specific. */
    public static RamAdmission ensureCpuRam(KAIModelKey requiredModel, long requiredBytes) {
        return ensureHostRam(requiredModel, requiredBytes);
    }

    private static KAILocalResourceAdmissionException admissionRejected(KAIModelKey model,
            String resourceKind, long modelBytes, long requestedBytes, long availableBytes,
            long deficitBytes, String reasonCode, String message) {
        String modelId = model == null ? "" : model.id();
        System.err.println("[KAI-LOCAL-ADMISSION] model=" + modelId
                + " resource=" + resourceKind
                + " status=REJECTED"
                + " modelBytes=" + Math.max(0L, modelBytes)
                + " requestedBytes=" + Math.max(0L, requestedBytes)
                + " availableBytes=" + Math.max(0L, availableBytes)
                + " deficitBytes=" + Math.max(0L, deficitBytes)
                + " reasonCode=" + reasonCode);
        return new KAILocalResourceAdmissionException(message, modelId, resourceKind,
                modelBytes, requestedBytes, availableBytes, deficitBytes, reasonCode);
    }

    private static long saturatingAdd(long a, long b) {
        a = Math.max(0L, a); b = Math.max(0L, b);
        return Long.MAX_VALUE - a < b ? Long.MAX_VALUE : a + b;
    }
}
