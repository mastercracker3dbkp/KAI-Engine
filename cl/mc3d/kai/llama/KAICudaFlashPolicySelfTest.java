package cl.mc3d.kai.llama;

/** CPU-only regression tests; no CUDA driver required. */
public final class KAICudaFlashPolicySelfTest {
    private KAICudaFlashPolicySelfTest() { }
    public static void main(String[] args) {
        int tests = 0;
        if (!KAICudaFlashPolicy.eligible(true,false,32,8,128)) throw new AssertionError("GQA"); tests++;
        if (!KAICudaFlashPolicy.eligible(true,false,8,8,128)) throw new AssertionError("MHA"); tests++;
        for (int[] shape : new int[][]{{0,8,128},{32,0,128},{30,8,128},{32,8,64},{32,8,256}}) {
            if (KAICudaFlashPolicy.eligible(true,false,shape[0],shape[1],shape[2]))
                throw new AssertionError("invalid geometry");
            tests++;
        }
        if (KAICudaFlashPolicy.eligible(false,false,32,8,128)) throw new AssertionError("opt-in"); tests++;
        if (KAICudaFlashPolicy.eligible(true,true,32,8,128)) throw new AssertionError("disabled"); tests++;
        if (KAICudaFlashPolicy.savedScoreWorkspaceBytes(16,32,256)!=1_048_576L)
            throw new AssertionError("memory"); tests++;
        try {KAICudaFlashPolicy.savedScoreWorkspaceBytes(Integer.MAX_VALUE,Integer.MAX_VALUE,Integer.MAX_VALUE);
             throw new AssertionError("overflow");}
        catch (ArithmeticException expected) { tests++; }
        String previous = System.getProperty("kai.cuda.flash.maxRatio");
        try {
            System.setProperty("kai.cuda.flash.maxRatio","0.93");
            if (KAICudaFlashPolicy.maxRatio()!=0.93) throw new AssertionError("limit"); tests++;
            for (String bad : new String[]{"NaN","2","0","abc"}) {
                System.setProperty("kai.cuda.flash.maxRatio",bad);
                if (KAICudaFlashPolicy.maxRatio()!=0.95) throw new AssertionError("invalid limit: "+bad);
                tests++;
            }
        } finally {
            if (previous==null) System.clearProperty("kai.cuda.flash.maxRatio");
            else System.setProperty("kai.cuda.flash.maxRatio",previous);
        }
        System.out.println("KAICudaFlashPolicySelfTest PASS cases="+tests);
    }
}
