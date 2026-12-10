package cl.mc3d.kai.llama;

import java.util.Arrays;

/** Verify multimodal 4-axis positions across layer-major causal batches. */
public final class KAIQwen35RopeBatchSelfTest {
    private static int checks;
    private static void eq(boolean cond,String text) { if(!cond)throw new AssertionError(text);checks++; }
    private static void same(int[] a,int[] b,String where){eq(Arrays.equals(a,b),where);}
    public static void main(String[] args) {
        var scalar=new KAIQwen35RopeSchedule();
        var batch=new KAIQwen35RopeSchedule();
        int[][] coordinates = new int[64][];
        for(int i=0;i<coordinates.length;i++) {
            if(i>=10 && i<26) coordinates[i]=new int[]{10,10+(i-10)%4,10+(i-10)/4,0};
            if(i>=33 && i<57) coordinates[i]=new int[]{21,21+(i-33)%6,21+(i-33)/6,0};
        }
        int[][] truth=new int[coordinates.length][];
        for(int i=0;i<coordinates.length;i++) {
            truth[i]=scalar.prepare(i,coordinates[i]);
            scalar.commit(i);
        }
        batch.prepareBatch(0,coordinates);
        for(int i=coordinates.length-1;i>=0;i--)same(truth[i],batch.positions(i),"axes "+i);
        eq(batch.nextLogicalPosition()==0,"no speculative commit");
        batch.commitBatch(0,coordinates.length);
        eq(batch.visualSeen()==scalar.visualSeen(),"media marker parity");
        eq(batch.nextLogicalPosition()==scalar.nextLogicalPosition(),"cursor parity");
        scalar.prepare(64,null);batch.prepare(64,null);
        same(scalar.positions(64),batch.positions(64),"continuation axis parity");
        scalar.commit(64);batch.commit(64);
        var failure=new KAIQwen35RopeSchedule();
        failure.prepareBatch(0,new int[][]{{0,1,0,0},null});
        eq(failure.nextLogicalPosition()==0,"failed transaction pending only");
        failure.abort();
        eq(failure.nextLogicalPosition()==0 && !failure.visualSeen(),"failed transaction no commit");
        failure.prepare(0,null);
        same(failure.positions(0),new int[]{0,0,0,0},"reset identity");
        failure.commit(0);
        System.out.println("[KAI-QWEN35-MROPE-BATCH-TEST] RESULT=PASS checks="+checks);
    }
}
