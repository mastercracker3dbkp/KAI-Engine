package cl.mc3d.kai.llama;

import java.util.Arrays;

/** Model-independent video frame/M-RoPE geometry through multiple 512-entry chunks. */
public final class KAIQwen35VideoBatchGeometrySelfTest {
    private static int checks;
    private static void ok(boolean b,String msg){ if(!b)throw new AssertionError(msg); checks++; }
    public static void main(String[] args) {
        int[] widths={5,6,8,4,3};
        int[] heights={4,3,3,5,6};
        int[] offsets={0,2,5,9,12}; // supplied model units, NOT inferred from PTS
        int[][] axes=new int[2251][];
        int cursor=0;
        for(int f=0;f<widths.length;f++) {
            int nx=widths[f],ny=heights[f],base=25+f*40;
            int temporal=KAIMropeTemporalCoordinates.temporalPosition(base,offsets[f]);
            for(int j=0;j<nx*ny;j++) {
                axes[cursor]=KAIMropeTemporalCoordinates.imagePatchPosition(base,temporal,nx,ny,j);
                ok(axes[cursor][0]==temporal,"frame T continuity");
                cursor++;
            }
            ok(KAIMropeTemporalCoordinates.nextLogicalPosition(base,temporal,nx,ny)
                    ==temporal+Math.max(nx,ny),"frame cursor");
        }
        // Other positions are text embeddings, all axes equal; real video still
        // keeps the physically distinct rows represented by the composer.
        for(int i=cursor;i<axes.length;i++)axes[i]=new int[]{100+i,100+i,100+i,100+i};
        var single=new KAIQwen35RopeSchedule();
        var chunks=new KAIQwen35RopeSchedule();
        for(int i=0;i<axes.length;i++) {
            int[] a=single.prepare(i,axes[i]);
            single.commit(i);
            ok(Arrays.equals(a,axes[i]),"reference axis");
        }
        int start=0;int[] sizes={512,512,512,512,203};
        for(int size:sizes) {
            int[][] sub=Arrays.copyOfRange(axes,start,start+size);
            chunks.prepareBatch(start,sub);
            for(int i=0;i<size;i++)
                ok(Arrays.equals(chunks.positions(start+i),axes[start+i]),"physical MRoPE row");
            chunks.commitBatch(start,size);
            start+=size;
        }
        ok(start==2251,"all physical entries accounted");
        ok(chunks.nextLogicalPosition()==single.nextLogicalPosition(),"logical cursor exact across chunks");
        ok(chunks.visualSeen() && single.visualSeen(),"visual state persists between batches");
        System.out.println("[KAI-QWEN35-VIDEO-BATCH-GEOMETRY] RESULT=PASS checks="+checks
                +" entries=2251 batch=512 chunks=5 videoFrames=5");
    }
}
