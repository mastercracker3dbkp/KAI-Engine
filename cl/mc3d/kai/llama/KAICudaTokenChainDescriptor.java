package cl.mc3d.kai.llama;

import java.util.concurrent.atomic.AtomicLong;

/**
 * V6.32.0 passive descriptor for the eventual token-wide resident GPU chain.
 * It observes completed layer stages but cannot alter scheduling/fence policy.
 */
public final class KAICudaTokenChainDescriptor {
    private static final AtomicLong LAYERS = new AtomicLong();
    private static final AtomicLong ATTN_O_NOSYNC = new AtomicLong();
    private static final AtomicLong TOKEN_CHECKPOINTS = new AtomicLong();
    private KAICudaTokenChainDescriptor() { }
    static void observeLayer(boolean attnONoSync) { LAYERS.incrementAndGet(); if (attnONoSync) ATTN_O_NOSYNC.incrementAndGet(); }
    static void observeCheckpoint() { TOKEN_CHECKPOINTS.incrementAndGet(); }
    public static long layers() { return LAYERS.get(); }
    public static long attentionONoSyncLayers() { return ATTN_O_NOSYNC.get(); }
    public static long tokenCheckpoints() { return TOKEN_CHECKPOINTS.get(); }
    public static String authority() { return "OBSERVATION_ONLY_V6.32.0"; }
    public static void reset() { LAYERS.set(0L); ATTN_O_NOSYNC.set(0L); TOKEN_CHECKPOINTS.set(0L); }
}
