package cl.mc3d.kai.llama;

/** No GPU required: capacity policies and growth invariants. */
public final class KAICudaPrefillKvCapacitySelfTest {
    private KAICudaPrefillKvCapacitySelfTest() { }
    private static void check(boolean pass,String message){if(!pass)throw new AssertionError(message);}
    public static void main(String[] args){
        String enabled=System.getProperty("kai.cuda.prefill.kv.compact.enabled");
        String spare=System.getProperty("kai.cuda.prefill.kv.decodeHeadroom");
        try {
            System.setProperty("kai.cuda.prefill.kv.compact.enabled","true");
            System.clearProperty("kai.cuda.prefill.kv.decodeHeadroom");
            check(KAICudaPrefillKvCapacity.choose(2322,0,true)==2624,"six-frame prefill compact capacity");
            check(KAICudaPrefillKvCapacity.choose(2322,0,false)==4096,"CPU fallback unchanged");
            check(KAICudaPrefillKvCapacity.choose(900,0,true)==1024,"short prompt legacy");
            check(KAICudaPrefillKvCapacity.choose(2322,2624,true)==2624,"reuse existing");
            check(KAICudaPrefillKvCapacity.choose(2650,2624,false)==2944,"compact decode growth");
            check(KAICudaPrefillKvCapacity.choose(4000,0,true)==4096,"no greater than legacy");
            check(KAICudaPrefillKvCapacity.choose(5000,4096,false)==8192,"legacy decode growth unchanged");
            System.setProperty("kai.cuda.prefill.kv.decodeHeadroom","0");
            check(KAICudaPrefillKvCapacity.choose(2322,0,true)==2368,"zero headroom");
            System.setProperty("kai.cuda.prefill.kv.decodeHeadroom","100000");
            check(KAICudaPrefillKvCapacity.choose(2322,0,true)==3392,"bounded headroom");
            System.setProperty("kai.cuda.prefill.kv.compact.enabled","false");
            check(KAICudaPrefillKvCapacity.choose(2322,0,true)==4096,"switch-off exact legacy");
            check(KAICudaPrefillKvCapacity.choose(1,0,true)==64,"minimum capacity");
            // 36-layer Qwen3-VL example: 2322 prompt positions,
            // 8 KV heads * 128 F32 dimensions * K+V.
            long oldKv=(long)36*8*4096*128*2*Float.BYTES;
            long newKv=(long)36*8*2624*128*2*Float.BYTES;
            check(oldKv-newKv==414L*1024*1024,"414 MiB KV allocation reduction");
            long workspaceReduction=(long)(4096-2624)*128*32*2*Float.BYTES;
            check(workspaceReduction==46L*1024*1024,"46 MiB attention workspace reduction");
            long unusedQkvUpload=(long)2322*(4096+1024+1024)*Float.BYTES;
            check(unusedQkvUpload==57065472L,"54.4 MiB unused resident upload reduction");
            System.out.println("KAICudaPrefillKvCapacitySelfTest PASS: 14 cases");
        } finally {
            if(enabled==null)System.clearProperty("kai.cuda.prefill.kv.compact.enabled");else System.setProperty("kai.cuda.prefill.kv.compact.enabled",enabled);
            if(spare==null)System.clearProperty("kai.cuda.prefill.kv.decodeHeadroom");else System.setProperty("kai.cuda.prefill.kv.decodeHeadroom",spare);
        }
    }
}
