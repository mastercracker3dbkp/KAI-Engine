package cl.mc3d.kai.llama;

import java.util.Objects;

/** Per-context M-RoPE selection, never shared between sequences or GPU work. */
public final class KAIQwen35RopeSchedule {
    private int pendingPosition=-1;
    private int[] pendingAxes;
    private int nextLogicalPosition;
    private boolean visualSeen;
    private int batchStart=-1;
    private int[][] batchAxes;
    private int batchNextLogical;
    private boolean batchVisualSeen;

    /** Prepare a single graph token before any stateful layer may run. */
    public synchronized int[] prepare(int physicalPosition, int[] explicitAxes) {
        if (physicalPosition < 0 || pendingPosition >= 0 || batchStart >= 0)
            throw new IllegalStateException("QWEN35_MROPE_PENDING_POSITION");
        int[] axes;
        if (explicitAxes != null) {
            if (explicitAxes.length != 4) throw new IllegalArgumentException("QWEN35_MROPE_AXES_LENGTH");
            axes=explicitAxes.clone();
            for (int axis:axes) if(axis<0)throw new IllegalArgumentException("QWEN35_MROPE_AXES_NEGATIVE");
        } else {
            int logical = visualSeen ? nextLogicalPosition : physicalPosition;
            axes=new int[]{logical,logical,logical,logical};
        }
        pendingPosition=physicalPosition;
        pendingAxes=axes;
        return axes.clone();
    }
    /** Prepare all positional axes before a layer-major prefill. The preview
     * of logical positions is committed only once the shared graph succeeds. */
    public synchronized void prepareBatch(int start, int[][] explicitAxes) {
        if (start < 0 || explicitAxes == null || explicitAxes.length == 0
                || pendingPosition >= 0 || batchStart >= 0)
            throw new IllegalStateException("QWEN35_MROPE_BATCH_PENDING");
        int[][] prepared=new int[explicitAxes.length][4];
        int next=nextLogicalPosition;
        boolean seen=visualSeen;
        for (int i=0;i<prepared.length;i++) {
            int physical=Math.addExact(start,i);
            int[] axes=explicitAxes[i];
            if (axes != null) {
                if (axes.length!=4) throw new IllegalArgumentException("QWEN35_MROPE_BATCH_AXES_WIDTH");
                for (int v:axes) if (v<0) throw new IllegalArgumentException("QWEN35_MROPE_BATCH_NEGATIVE");
                prepared[i]=axes.clone();
            } else {
                int logical=seen?next:physical;
                prepared[i]=new int[]{logical,logical,logical,logical};
            }
            int[] a=prepared[i];
            next=Math.addExact(Math.max(Math.max(a[0],a[1]),Math.max(a[2],a[3])),1);
            if (!(a[0]==a[1] && a[0]==a[2] && a[0]==a[3])) seen=true;
        }
        batchStart=start;
        batchAxes=prepared;
        batchNextLogical=next;
        batchVisualSeen=seen;
    }
    public synchronized void commitBatch(int start, int count) {
        if (start!=batchStart || batchAxes==null || count!=batchAxes.length)
            throw new IllegalStateException("QWEN35_MROPE_BATCH_NOT_PREPARED");
        nextLogicalPosition=batchNextLogical;
        visualSeen=batchVisualSeen;
        batchStart=-1;
        batchAxes=null;
    }

    public synchronized int[] positions(int physicalPosition) {
        if (batchAxes!=null && physicalPosition>=batchStart
                && (long)physicalPosition < (long)batchStart+batchAxes.length)
            return batchAxes[physicalPosition-batchStart].clone();
        if (physicalPosition != pendingPosition || pendingAxes == null)
            throw new IllegalStateException("QWEN35_MROPE_POSITION_NOT_PREPARED");
        return pendingAxes.clone();
    }
    /** Called only after the shared graph has committed all layers. */
    public synchronized void commit(int physicalPosition) {
        int[] axes=positions(physicalPosition);
        int maximum=Math.max(Math.max(axes[0],axes[1]),Math.max(axes[2],axes[3]));
        nextLogicalPosition=Math.addExact(maximum,1);
        if (!(axes[0]==axes[1] && axes[0]==axes[2] && axes[0]==axes[3])) visualSeen=true;
        pendingPosition=-1; pendingAxes=null;
    }
    public synchronized void abort() {
        pendingPosition=-1;pendingAxes=null;batchStart=-1;batchAxes=null;
    }
    public synchronized void clear() {
        abort(); nextLogicalPosition=0; visualSeen=false;
    }
    public synchronized int nextLogicalPosition() { return nextLogicalPosition; }
    public synchronized boolean visualSeen() { return visualSeen; }
}
