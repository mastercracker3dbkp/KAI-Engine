package cl.mc3d.kai.llama;

/** Portable CPU checks; not a CUDA/FFM or performance certification. */
public final class KAICudaTextBatchRopePlanSelfTest {
    private static int checks;
    private KAICudaTextBatchRopePlanSelfTest() { }
    private static void check(boolean ok, String name) {
        checks++;
        if (!ok) throw new AssertionError(name);
    }
    private static float[] reference(float[] input,int heads,int dim,int rope,int position,float base,boolean neox) {
        float[] result=input.clone();
        for(int h=0;h<heads;h++){
            for(int p=0;p<rope/2;p++){
                int i=h*dim+(neox?p:p*2), j=h*dim+(neox?rope/2+p:p*2+1);
                double angle=position/Math.pow(base,(2d*p)/rope);
                double c=Math.cos(angle),s=Math.sin(angle);
                double x=input[i],y=input[j];
                result[i]=(float)(x*c-y*s);
                result[j]=(float)(x*s+y*c);
            }
        }
        return result;
    }
    public static void main(String[] args) {
        check(!KAICudaTextBatchRopePlan.eligible(4,128,128,1_000_000f),"short prompts");
        check(KAICudaTextBatchRopePlan.eligible(2447,128,128,1_000_000f),"text geometry");
        check(KAICudaTextBatchRopePlan.eligible(2376,128,64,500_000f),"partial RoPE");
        check(!KAICudaTextBatchRopePlan.eligible(128,128,129,1_000_000f),"odd dims");
        check(!KAICudaTextBatchRopePlan.eligible(128,64,128,1_000_000f),"too wide");
        check(!KAICudaTextBatchRopePlan.eligible(128,128,128,Float.NaN),"invalid base");
        for(int start : new int[] {0,17,1024}) {
            int[][] positions=KAICudaTextBatchRopePlan.positions(start,96);
            check(positions.length==96,"positions count");
            check(positions[0][0]==start && positions[95][3]==start+95,"positions bounds");
            for(int[] row:positions) check(row[0]==row[1] && row[1]==row[2] && row[2]==row[3],"all channels equal");
        }
        for(int rope : new int[] {32,64,128}) {
            int[] section=KAICudaTextBatchRopePlan.sections(rope);
            check(section[0]==rope/2 && section[1]==0 && section[2]==0 && section[3]==0,"sections");
            for(boolean neox : new boolean[] {false,true}) {
                for(int pos : new int[] {0,1,137,2376}) {
                    float[] x=new float[2*128];
                    for(int i=0;i<x.length;i++)x[i]=(float)(Math.sin(i*0.071)*0.25);
                    float[] want=reference(x,2,128,rope,pos,1_000_000f,neox);
                    float[] got=x.clone();
                    KAICudaTextBatchRopePlan.rotate(got,2,128,rope,pos,1_000_000f,neox);
                    float max=0;
                    for(int i=0;i<x.length;i++)max=Math.max(max,Math.abs(want[i]-got[i]));
                    check(max<0.00001f,"reference pairing rope="+rope+" neox="+neox+" pos="+pos);
                    // The unrotated tail must never change.
                    if(rope<128)for(int h=0;h<2;h++)for(int d=rope;d<128;d++)
                        check(got[h*128+d]==x[h*128+d],"tail unchanged");
                }
            }
        }
        System.out.println("[KAI-CUDA-TEXT-BATCH-PLAN-SELFTEST] PASS checks="+checks);
    }
}
