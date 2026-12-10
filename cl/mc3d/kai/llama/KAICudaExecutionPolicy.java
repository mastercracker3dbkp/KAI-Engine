package cl.mc3d.kai.llama;

/**
 * V6.32.0 central policy surface for staged CUDA residency work.
 * Active authority in this release: exact CPU KV mirror checkpoint once per
 * token using one contiguous device staging buffer + one D2H. Replay and
 * multi-token checkpointing remain prepared but non-authoritative.
 */
public final class KAICudaExecutionPolicy {
    private KAICudaExecutionPolicy() { }

    public static int layerFenceBatchSize() {
        int configured = Integer.getInteger("kai.cuda.layerHandoff.fenceBatchSize", 4);
        return Math.max(1, Math.min(256, configured));
    }

    /** V6.32.0 exact mirror is deferred only until token end. */
    public static boolean kvTokenCheckpointEnabled() {
        return Boolean.parseBoolean(System.getProperty("kai.cuda.kvMirror.tokenCheckpoint.enabled", "true"));
    }

    /** Future multi-token lazy mirror request. Not effective in V6.32.0. */
    public static boolean kvMirrorLazyEnabled() {
        return Boolean.parseBoolean(System.getProperty("kai.cuda.kvMirror.lazy.enabled", "false"));
    }

    /** Prepared future interval; V6.32.0 effective interval is exactly one token. */
    public static int kvCheckpointIntervalTokens() {
        int configured = Integer.getInteger("kai.cuda.kvMirror.checkpointIntervalTokens", 8);
        return Math.max(1, Math.min(4096, configured));
    }

    public static int kvCheckpointEffectiveIntervalTokens() { return 1; }

    public static boolean kvReplayEnabled() {
        return Boolean.parseBoolean(System.getProperty("kai.cuda.kvMirror.replay.enabled", "false"));
    }

    public static boolean residentEpochsEnabled() {
        return Boolean.parseBoolean(System.getProperty("kai.cuda.residentEpoch.enabled", "true"));
    }

    public static boolean gpuKvSeedApiEnabled() {
        return Boolean.parseBoolean(System.getProperty("kai.cuda.prefill.kvSeed.api.enabled", "true"));
    }

    public static boolean recoveryJournalEnabled() {
        return Boolean.parseBoolean(System.getProperty("kai.cuda.recoveryJournal.enabled", "true"));
    }

    public static boolean fenceAutotunerPrepared() {
        return Boolean.parseBoolean(System.getProperty("kai.cuda.fence.autotuner.prepared", "true"));
    }

    public static int[] fenceAutotuneCandidates() { return new int[] { 4, 8, 14, 28 }; }

    /** V6.32.0 diagnostic-only; production authority remains layerFenceBatchSize(). */
    public static boolean fenceAutotunerExecutionEnabled() {
        return Boolean.parseBoolean(System.getProperty("kai.cuda.fence.autotuner.execute", "true"));
    }

    public static boolean cudaEventTimingEnabled() {
        return Boolean.parseBoolean(System.getProperty("kai.cuda.events.enabled", "true"));
    }

    public static boolean outputResidentPlanEnabled() {
        return Boolean.parseBoolean(System.getProperty("kai.cuda.output.residentPlan.enabled", "true"));
    }

    public static boolean tokenWideSchedulerPrepared() {
        return Boolean.parseBoolean(System.getProperty("kai.cuda.tokenWideScheduler.prepared", "true"));
    }

    public static boolean replayFaultInjectionEnabled() {
        return Boolean.parseBoolean(System.getProperty("kai.cuda.replay.faultInjection.enabled", "false"));
    }

    /** Future token-wide chain descriptor is observable but cannot change authority. */
    public static boolean tokenChainDescriptorEnabled() {
        return Boolean.parseBoolean(System.getProperty("kai.cuda.tokenChain.descriptor.enabled", "true"));
    }

    public static int checkpointRingCapacity() {
        int configured = Integer.getInteger("kai.cuda.kvMirror.checkpointRing.capacity", 8);
        return Math.max(2, Math.min(64, configured));
    }

    /** V6.32.0 prepares but does not activate multi-token checkpoint authority. */
    public static boolean multiTokenCheckpointEffective() { return false; }

    public static boolean vramPlannerEnabled() {
        return Boolean.parseBoolean(System.getProperty("kai.cuda.vramPlanner.enabled", "true"));
    }

    public static String fencePolicyName() {
        return "CENTRAL_PHYSICAL_AUTOTUNE_POST_FFN_V6.32.0";
    }
}
