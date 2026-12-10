package cl.mc3d.kai.llama;

/**
 * Immutable V6.32.0 accounting for physical batched prompt projections.
 * Q2_K/Q3_K are explicit, including role-level timing needed to plan the
 * future mixed GPU BatchN activation without inference-state instrumentation.
 */
public record KAIPrefillMetrics(
        long projections, long packedProjections, long vectors,
        long q4kProjections, long q6kProjections, long q2kProjections, long q3kProjections,
        long f32Projections, long fallbackProjections,
        long projectionNanos, long q4kProjectionNanos, long q6kProjectionNanos,
        long q2kProjectionNanos, long q3kProjectionNanos,
        long q2qProjections, long q2kAttnProjections, long q2GateProjections, long q2UpProjections,
        long q3AttnOProjections, long q3DownProjections,
        long q2qNanos, long q2kAttnNanos, long q2GateNanos, long q2UpNanos,
        long q3AttnONanos, long q3DownNanos) {

    public KAIPrefillMetrics {
        long[] values={projections,packedProjections,vectors,q4kProjections,q6kProjections,q2kProjections,q3kProjections,
            f32Projections,fallbackProjections,projectionNanos,q4kProjectionNanos,q6kProjectionNanos,q2kProjectionNanos,q3kProjectionNanos,
            q2qProjections,q2kAttnProjections,q2GateProjections,q2UpProjections,q3AttnOProjections,q3DownProjections,
            q2qNanos,q2kAttnNanos,q2GateNanos,q2UpNanos,q3AttnONanos,q3DownNanos};
        for(long v:values)if(v<0)throw new IllegalArgumentException("negative prefill metric");
        if(packedProjections>projections||q4kProjections+q6kProjections+q2kProjections+q3kProjections>packedProjections
                ||f32Projections>projections||fallbackProjections>projections)
            throw new IllegalArgumentException("inconsistent prefill metrics");
    }

    public static KAIPrefillMetrics zero(){return new KAIPrefillMetrics(0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0);}

    public KAIPrefillMetrics plus(KAIPrefillMetrics o){
        if(o==null)return this;
        return new KAIPrefillMetrics(
            projections+o.projections,packedProjections+o.packedProjections,vectors+o.vectors,
            q4kProjections+o.q4kProjections,q6kProjections+o.q6kProjections,q2kProjections+o.q2kProjections,q3kProjections+o.q3kProjections,
            f32Projections+o.f32Projections,fallbackProjections+o.fallbackProjections,
            projectionNanos+o.projectionNanos,q4kProjectionNanos+o.q4kProjectionNanos,q6kProjectionNanos+o.q6kProjectionNanos,
            q2kProjectionNanos+o.q2kProjectionNanos,q3kProjectionNanos+o.q3kProjectionNanos,
            q2qProjections+o.q2qProjections,q2kAttnProjections+o.q2kAttnProjections,q2GateProjections+o.q2GateProjections,q2UpProjections+o.q2UpProjections,
            q3AttnOProjections+o.q3AttnOProjections,q3DownProjections+o.q3DownProjections,
            q2qNanos+o.q2qNanos,q2kAttnNanos+o.q2kAttnNanos,q2GateNanos+o.q2GateNanos,q2UpNanos+o.q2UpNanos,
            q3AttnONanos+o.q3AttnONanos,q3DownNanos+o.q3DownNanos);
    }

    public long physicalBatchProjections(){return projections-fallbackProjections;}
    public boolean usedPhysicalBatch(){return physicalBatchProjections()>0&&vectors>projections;}
}
