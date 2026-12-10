package cl.mc3d.kai.llama;

/** Pure geometry and fallback checks; the GPU PTX probe still runs on the NVIDIA host. */
public final class KAICudaFp16KvPolicySelfTest {
    private KAICudaFp16KvPolicySelfTest() { }
    private static void check(boolean ok, String what) { if (!ok) throw new AssertionError(what); }
    public static void main(String[] args) {
        int cases=0;
        check(KAICudaFp16KvPolicy.eligible(true,true,false,true,true,32,8,128), "Qwen VL eligible");cases++;
        check(!KAICudaFp16KvPolicy.eligible(false,true,false,true,true,32,8,128), "no decode-only promotion");cases++;
        check(!KAICudaFp16KvPolicy.eligible(true,false,false,true,true,32,8,128), "no host-primary promotion");cases++;
        check(!KAICudaFp16KvPolicy.eligible(true,true,true,true,true,32,8,128), "no host mirror promotion");cases++;
        check(!KAICudaFp16KvPolicy.eligible(true,true,false,false,true,32,8,128), "explicit opt out");cases++;
        check(!KAICudaFp16KvPolicy.eligible(true,true,false,true,false,32,8,128), "grid disabled");cases++;
        check(!KAICudaFp16KvPolicy.eligible(true,true,false,true,true,32,8,64), "wrong head dimension");cases++;
        check(!KAICudaFp16KvPolicy.eligible(true,true,false,true,true,7,2,128), "noninteger GQA");cases++;
        check(!KAICudaFp16KvPolicy.eligible(true,true,false,true,true,0,8,128), "zero query heads");cases++;
        check(!KAICudaFp16KvPolicy.eligible(true,true,false,true,true,32,0,128), "zero KV heads");cases++;
        long f32 = KAICudaFp16KvPolicy.deviceBytes(36,4992,8,128,false);
        long f16 = KAICudaFp16KvPolicy.deviceBytes(36,4992,8,128,true);
        check(f32 == f16*2, "half precision saves exactly 50% KV");cases++;
        check(f16 == 736_100_352L, "physical Qwen VL bytes across 36 layers");cases++;
        check(KAICudaFp16KvPolicy.deviceBytes(36,8192,8,128,true)==1_207_959_552L,"8K half budget");cases++;
        try { KAICudaFp16KvPolicy.deviceBytes(0,1024,8,128,true); throw new AssertionError("invalid accepted"); }
        catch(IllegalArgumentException expected) {cases++;}
        try { KAICudaFp16KvPolicy.deviceBytes(Integer.MAX_VALUE,Integer.MAX_VALUE,1024,128,true); throw new AssertionError("overflow accepted"); }
        catch(ArithmeticException expected) {cases++;}
        System.out.println("KAICudaFp16KvPolicySelfTest PASS cases="+cases);
    }
}
