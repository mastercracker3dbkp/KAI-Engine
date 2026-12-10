package cl.mc3d.kai.llama;

import java.util.Arrays;

/** Portable, deterministic checks; not a real GGUF/CUDA numerical certification. */
public final class KAIPrefillBatchSchedulerSelfTest {
    private static int checks;
    private KAIPrefillBatchSchedulerSelfTest() { }
    private static void check(boolean condition, String label) {
        if (!condition) throw new AssertionError(label);
        checks++;
    }
    private static void rejects(Runnable operation, String message) {
        boolean rejected = false;
        try { operation.run(); } catch (IllegalArgumentException | IndexOutOfBoundsException expected) {
            rejected = true;
        }
        check(rejected, message);
    }
    public static void main(String[] args) {
        check(KAIPrefillBatchScheduler.chunkCount(2251,512) == 5, "2251/512 -> 5");
        check(KAIPrefillBatchScheduler.chunkCount(512,512) == 1, "exact fit");
        check(KAIPrefillBatchScheduler.chunkCount(513,512) == 2, "one overflow");
        rejects(() -> KAIPrefillBatchScheduler.chunkCount(1,0), "zero batch rejected");

        // Real user geometry: 496 textual + 1755 visual entries; six planes of
        // position/cross-window consistency are exercised without a GGUF file.
        final int total=2251, width=8;
        KAILlamaBatch original = new KAILlamaBatch(total,width,1);
        for (int i=0;i<total;i++) {
            float[] embedding = new float[width];
            for (int d=0;d<width;d++) embedding[d] = i * 0.25f + d;
            int[] axes = i >= 496 && i < 2251
                    ? new int[]{i / 8, i % 32, (i / 32) % 32, i / 16}
                    : new int[]{i,i,i,i};
            original.addEmbeddingMrope(embedding,i,axes,0,
                    i == 100 || i == 512 || i == total-1);
        }
        check(original.tokenCount() == total, "all entries");
        check(original.hasCustomRopePositions(), "M-RoPE detected");
        KAIPrefillBatchScheduler.validate(original,0,4096,1,256000);
        checks++;
        int[] sizes={512,512,512,512,203};
        int offset=0, num=0, logitsSeen=0;
        for(int length:sizes) {
            KAILlamaBatch piece=original.slice(offset,length);
            check(piece.tokenCount()==length,"piece length " + num);
            check(piece.hasCustomRopePositions(),"preserve global custom mode " + num);
            check(piece.maxSequences()==1,"preserve maxSequences " + num);
            check(piece.embeddingSize()==width,"preserve width " + num);
            for(int i=0;i<length;i++) {
                int global=offset+i;
                check(piece.position(i)==global,"physical position " + global);
                check(piece.sequenceCount(i)==1 && piece.sequenceId(i,0)==0,"sequence " + global);
                check(piece.outputLogits(i)==original.outputLogits(global),"logits flag " + global);
                int[] expected=new int[4], actual=new int[4];
                original.copyRopePosition(global,expected);
                piece.copyRopePosition(i,actual);
                check(Arrays.equals(actual,expected),"M-RoPE planes " + global);
                for(int d=0;d<width;d++)
                    check(Float.floatToIntBits(piece.embedding(i,d))
                            == Float.floatToIntBits(original.embedding(global,d)),"embedding " + global + ":" + d);
                if(piece.outputLogits(i)) logitsSeen++;
            }
            offset+=length;
            num++;
        }
        check(offset==2251 && num==5,"5 successive chunks");
        check(logitsSeen==3,"nonterminal and terminal logits preserved");
        check(original.tokenCount()==2251,"original source remains intact");
        KAILlamaBatch modified=original.slice(500,32);
        modified.outputLogits(12,false);
        check(original.outputLogits(512),"sliced buffers are independent");
        modified.clear();
        check(original.tokenCount()==2251,"freeing slice does not free source");

        // Token-mode prompts and multiple sequence IDs are copied without
        // normalizing to sequence 0.
        KAILlamaBatch tokens=new KAILlamaBatch(5,0,3);
        for(int i=0;i<5;i++)tokens.addToken(i+10,i,new int[]{0,2},i==4);
        KAILlamaBatch tokenPart=tokens.slice(2,3);
        check(tokenPart.usesTokens() && tokenPart.token(0)==12,"token IDs sliced");
        check(tokenPart.sequenceCount(1)==2 && tokenPart.sequenceId(1,1)==2,"multiple sequence IDs");
        check(tokenPart.outputLogits(2),"terminal logits copied");
        KAIPrefillBatchScheduler.validate(tokens,0,6,3,100);
        checks++;
        rejects(()->original.slice(-1,1),"negative offset");
        rejects(()->original.slice(0,0),"empty slice");
        rejects(()->original.slice(2200,100),"slice overrun");
        rejects(()->KAIPrefillBatchScheduler.validate(original,0,2250,1,256000),"context too small");
        rejects(()->KAIPrefillBatchScheduler.validate(original,1,4096,1,256000),"positions changed");
        KAILlamaBatch bad=new KAILlamaBatch(2,2,1);
        bad.addEmbedding(new float[]{1f,1f},0,0,false);
        bad.addEmbedding(new float[]{Float.NaN,0f},1,0,true);
        rejects(()->KAIPrefillBatchScheduler.validate(bad,0,4096,1,256000),"late nonfinite value prevalidated");
        // Exercise the exact dispatch core with one persistent simulated
        // session. The fake decoder retains its position and requested logits.
        final class Session implements KAIPrefillBatchScheduler.Continuation {
            int position, calls, begins, ends;
            boolean failed, running;
            final java.util.List<Integer> outputs=new java.util.ArrayList<>();
            @Override public void beginChunkedPrefill() {
                if (running || begins != 0) throw new AssertionError("double start");
                running=true; begins++;
            }
            @Override public void endChunkedPrefill(boolean success) {
                if (!running) throw new AssertionError("not running");
                running=false; ends++;
                if (!success) { failed=true; outputs.clear(); }
            }
            int handle(KAILlamaBatch part) {
                if (!running || failed) throw new AssertionError("invalid state");
                calls++;
                for (int j=0;j<part.tokenCount();j++) {
                    check(part.position(j)==position,"shared decoder continuity");
                    if(part.outputLogits(j)) outputs.add(position);
                    position++;
                }
                return 0;
            }
        }
        Session completed=new Session();
        int result=KAIPrefillBatchScheduler.executeChunks(original,512,completed,completed::handle);
        check(result==0 && completed.position==2251,"five chunks complete same context");
        check(completed.calls==5 && completed.begins==1 && completed.ends==1,"single begin/end");
        check(completed.outputs.equals(java.util.List.of(100,512,2250)),"all requested logits survived");
        check(!completed.failed && !completed.running,"session remains valid");

        // Exercise the SAME slice lifecycle as KAIPrefillBatchScheduler.decode():
        // the decoder callback releases each slice in finally BEFORE the
        // scheduler prints its telemetry. No fake KAILlama implementation or
        // fabricated KAILlamaContext is needed: both real production types
        // have contracts/constructors that must not be weakened for a test.
        // The source prompt must remain valid after every release.
        Session productionLifecycle = new Session();
        final int[] releasedPieces = {0};
        int productionResult = KAIPrefillBatchScheduler.executeChunks(
                original, 512, productionLifecycle, piece -> {
                    try {
                        return productionLifecycle.handle(piece);
                    } finally {
                        piece.clear(); // Same effect as runtime.batchFree(piece).
                        releasedPieces[0]++;
                    }
                });
        check(productionResult == 0 && productionLifecycle.position == total,
                "freed chunks do not break scheduler progress logging");
        check(releasedPieces[0] == 5 && productionLifecycle.calls == 5,
                "every production slice released once");
        check(productionLifecycle.outputs.equals(java.util.List.of(100,512,2250)),
                "freed slices preserve requested logits");
        check(original.tokenCount() == total,
                "original prompt remains live after slice releases");
        System.out.println("[KAI-PREFILL-FREED-SLICES-TEST] PASS dispatched=5 freed=5"
                + " sourcePreserved=true logitsPreserved=true");

        Session rejected=new Session();
        int failureCode=KAIPrefillBatchScheduler.executeChunks(original,512,rejected,piece -> {
            if (rejected.calls==2) { rejected.calls++; return 7; }
            return rejected.handle(piece);
        });
        check(failureCode==7 && rejected.calls==3,"stop after failed third chunk");
        check(rejected.failed && rejected.outputs.isEmpty(),"failure discards partial logits");
        Session exception=new Session();
        boolean threw=false;
        try {
            KAIPrefillBatchScheduler.executeChunks(original,512,exception,piece -> {
                if (exception.calls==3) throw new IllegalStateException("simulated backend failure");
                return exception.handle(piece);
            });
        } catch (IllegalStateException expected) { threw=true; }
        check(threw && exception.failed && exception.outputs.isEmpty(),"exception invalidates continuation");
        check(exception.calls==3 && exception.ends==1,"exception halts immediately");
        System.out.println("[KAI-PREFILL-DISPATCH-TEST] PASS chunks=5 position=2251"
                +" requestedLogits=3 sameSession=true failureFailClosed=true");

        System.out.println("[KAI-PREFILL-BATCH-TEST] PASS checks="+checks
                +" samples=2251 chunks=5 capacity=512 positions=CONTIGUOUS"
                +" ropes=EXACT sequences=EXACT logits=EXACT certification=SYNTHETIC_ONLY");
    }
}
