package cl.mc3d.kai.llama;

import java.util.Random;

/**
 * Java21+ reference regression for Qwen3.5 GGUF V-head permutation.
 * llama.cpp's converter maps grouped HF heads [K0V0,K0V1,K1V0,K1V1]
 * onto tiled GGUF heads [K0V0,K1V0,K0V1,K1V1]. The conversion changes
 * V, Z, alpha/beta, conv V channels and the SSM head vectors, not Q/K.
 * This test intentionally has independent grouped-vs-tiled computations;
 * passing it is not certification against a real GGUF / llama.cpp logits.
 */
public final class KAIQwen35GGUFHeadLayoutSelfTest {
    private static int assertions;
    private static void check(boolean yes, String label) {
        assertions++;
        if (!yes) throw new AssertionError(label);
    }
    private static void near(float got, float expected, String label) {
        check(Float.isFinite(got) && Math.abs(got-expected) <= 3e-5f * Math.max(1f,Math.abs(expected)),
                label + " expected=" + expected + " got=" + got);
    }
    private static int hfHeadForTiled(int tiled, int keyHeads, int perKey) {
        return (tiled % keyHeads) * perKey + tiled / keyHeads;
    }
    private static void corePermutationAndContinuation() {
        int kh=3, vh=6, kd=4, vd=4, perKey=vh/kh;
        var grouped = new KAIQwen35GatedDeltaCore(kh,vh,kd,vd);
        var tiled = new KAIQwen35GatedDeltaCore(kh,vh,kd,vd,
                KAIQwen35GatedDeltaCore.HeadLayout.TILED_GGUF);
        var tiledRestored = new KAIQwen35GatedDeltaCore(kh,vh,kd,vd,
                KAIQwen35GatedDeltaCore.HeadLayout.TILED_GGUF);
        Random rnd=new Random(350584);
        for(int h=0;h<vh;h++) {
            check(grouped.keyHeadForValueHead(h)==h/perKey,"HF mapping " + h);
            check(tiled.keyHeadForValueHead(h)==h%kh,"GGUF tiled mapping " + h);
        }
        check(grouped.headLayout()==KAIQwen35GatedDeltaCore.HeadLayout.GROUPED_HF,"legacy compatibility");
        for(int token=0;token<60;token++) {
            float[] q=new float[kh*kd], k=new float[kh*kd];
            for(int j=0;j<q.length;j++) {q[j]=rnd.nextFloat()-.5f;k[j]=rnd.nextFloat()-.5f;}
            float[] vH=new float[vh*vd], gH=new float[vh], bH=new float[vh];
            for(int j=0;j<vH.length;j++)vH[j]=rnd.nextFloat()-.5f;
            for(int j=0;j<vh;j++) {gH[j]=-.01f-rnd.nextFloat();bH[j]=rnd.nextFloat();}
            float[] vT=new float[vH.length],gT=new float[vh],bT=new float[vh];
            for(int h=0;h<vh;h++) {
                int old=hfHeadForTiled(h,kh,perKey);
                gT[h]=gH[old];bT[h]=bH[old];
                System.arraycopy(vH,old*vd,vT,h*vd,vd);
            }
            float[] outH=grouped.step(q,k,vH,gH,bH);
            float[] outT=tiled.step(q,k,vT,gT,bT);
            for(int h=0;h<vh;h++)
                for(int d=0;d<vd;d++)near(outT[h*vd+d],outH[hfHeadForTiled(h,kh,perKey)*vd+d],
                        "delta output token=" + token + " vHead=" + h + " dim=" + d);
            float[] sH=grouped.copyState(),sT=tiled.copyState();
            for(int h=0;h<vh;h++) for(int n=0;n<kd*vd;n++)
                near(sT[h*kd*vd+n],sH[hfHeadForTiled(h,kh,perKey)*kd*vd+n],
                        "persistent GGUF state token="+token+" head="+h);
            if(token==29) {
                var saved=tiled.snapshot();
                check(tiledRestored.accepts(saved),"same-layout checkpoint accepted");
                check(!grouped.accepts(saved),"cross-layout checkpoint rejected");
                tiledRestored.restore(saved);
                check(tiledRestored.tokensProcessed()==30,"checkpoint cursor");
            } else if(token>=30) {
                // The checkpoint at 30 is tested by feeding the same projected
                // token to the restored state, as in resumed incremental decode.
                float[] restored=tiledRestored.step(q,k,vT,gT,bT);
                for(int i=0;i<restored.length;i++)near(restored[i],outT[i],"checkpoint continuation");
            }
        }
        check(grouped.tokensProcessed()==60 && tiled.tokensProcessed()==60,"full token count");
        check(tiledRestored.tokensProcessed()==60,"restored token count");
        try { tiled.keyHeadForValueHead(vh);throw new AssertionError("range must be checked"); }
        catch(IllegalArgumentException correct) {check(true,"out of range");}
    }
    private static void convPermutation() {
        int keyHeads=2,valueHeads=6,kd=3,vd=3,perKey=valueHeads/keyHeads;
        int qk=2*keyHeads*kd, channels=qk+valueHeads*vd,kernel=4;
        Random rand=new Random(62157);
        float[] wg=new float[channels*kernel], wt=new float[channels*kernel];
        for(int i=0;i<wg.length;i++)wg[i]=(rand.nextFloat()-.5f)*.2f;
        System.arraycopy(wg,0,wt,0,qk*kernel);
        for(int h=0;h<valueHeads;h++) {
            int old=hfHeadForTiled(h,keyHeads,perKey);
            System.arraycopy(wg,(qk+old*vd)*kernel,wt,(qk+h*vd)*kernel,vd*kernel);
        }
        var oldConv=new KAIQwen35GatedDeltaCore.CausalConvolution(channels,kernel,wg,null);
        var newConv=new KAIQwen35GatedDeltaCore.CausalConvolution(channels,kernel,wt,null);
        for(int t=0;t<57;t++) {
            float[] hg=new float[channels],ht=new float[channels];
            for(int c=0;c<channels;c++)hg[c]=rand.nextFloat()-.5f;
            System.arraycopy(hg,0,ht,0,qk);
            for(int h=0;h<valueHeads;h++)
                System.arraycopy(hg,qk+hfHeadForTiled(h,keyHeads,perKey)*vd,ht,qk+h*vd,vd);
            float[] a=oldConv.step(hg),b=newConv.step(ht);
            for(int c=0;c<qk;c++)near(a[c],b[c],"qk causal conv");
            for(int h=0;h<valueHeads;h++)for(int d=0;d<vd;d++)
                near(a[qk+hfHeadForTiled(h,keyHeads,perKey)*vd+d],b[qk+h*vd+d],
                        "v causal conv permutation");
        }
        check(oldConv.tokensProcessed()==newConv.tokensProcessed(),"conv cursor equality");
    }
    public static void main(String[] args) {
        corePermutationAndContinuation();
        convPermutation();
        System.out.println("QWEN35_GGUF_HEAD_LAYOUT PASS checks="+assertions
                +" mapping=GROUPED_HF_TO_TILED_GGUF recurrent=CONTINUOUS conv=CONTINUOUS"
                +" certification=REFERENCE_ONLY");
    }
}
