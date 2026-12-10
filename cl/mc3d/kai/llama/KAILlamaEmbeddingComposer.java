package cl.mc3d.kai.llama;

import java.util.List;
import java.util.Objects;

/**
 * V6.32.0 model-aware composer for text + media embeddings, including the
 * Qwen3-VL DeepStack planes. Text rows are padded with zero DeepStack planes;
 * media rows carry the base projection followed by the visual DeepStack planes.
 */
public final class KAILlamaEmbeddingComposer {
    private KAILlamaEmbeddingComposer() { }

    /** textSegments must contain mediaBlocks.size()+1 entries. */
    public static KAILlamaBatch compose(
            KAILlamaModel model,
            List<int[]> textSegments,
            List<float[][]> mediaBlocks,
            int startPosition,
            int sequenceId) {
        return compose(model, textSegments, mediaBlocks, null, startPosition, sequenceId);
    }

    /**
     * V6.32.0 Qwen M-RoPE aware composer. mediaMropeGrids contains {nx,ny}
     * in decoder-token space for each media block, or null/zero for ordinary
     * media. Physical KV slots remain contiguous while logical RoPE positions
     * follow libmtmd semantics.
     */
    public static KAILlamaBatch compose(
            KAILlamaModel model,
            List<int[]> textSegments,
            List<float[][]> mediaBlocks,
            List<int[]> mediaMropeGrids,
            int startPosition,
            int sequenceId) {
        return compose(model, textSegments, mediaBlocks, mediaMropeGrids,
                null, startPosition, sequenceId);
    }

    /**
     * Qwen3-VL video frame sequence: timestamps are already present in the
     * interleaved TEXT segments, each delimited visual frame has its spatial
     * M-RoPE grid. Qwen3-VL must not receive Qwen2.5 temporal-tick offsets.
     * The exact same KAILlamaBatch is consumed by CPU and CUDA forward paths.
     */
    public static KAILlamaBatch composeQwen3Video(
            KAILlamaModel model, List<int[]> textSegments,
            List<float[][]> frames, List<int[]> spatialGrids,
            List<Long> framePtsUs, int startPosition, int sequenceId) {
        if (frames == null || framePtsUs == null || spatialGrids == null
                || frames.isEmpty() || frames.size() != framePtsUs.size()
                || frames.size() != spatialGrids.size())
            throw new IllegalArgumentException("QWEN3_VIDEO_FRAME_LAYOUT_MISMATCH");
        long previous = -1L;
        for (int i = 0; i < framePtsUs.size(); i++) {
            Long pts = framePtsUs.get(i);
            int[] grid = spatialGrids.get(i);
            if (pts == null || pts <= previous || grid == null || grid.length < 2
                    || grid[0] <= 0 || grid[1] <= 0)
                throw new IllegalArgumentException("QWEN3_VIDEO_PTS_OR_GRID_INVALID index=" + i);
            previous = pts;
        }
        // Qwen3 video uses timestamp TEXT and T=1 spatial frame grids.
        // Do not invent a temporal RoPE frequency from microseconds.
        return compose(model, textSegments, frames, spatialGrids,
                null, startPosition, sequenceId);
    }

    /**
     * Temporal M-RoPE entry point. A temporal offset is an integer position
     * supplied by the upstream video processor in the MODEL'S temporal units,
     * not milliseconds or a frame index implicitly converted here. Null keeps
     * the existing image positioning unchanged. The caller must retain frame
     * order and perform model-specific timestamp-to-position conversion.
     */
    public static KAILlamaBatch compose(
            KAILlamaModel model,
            List<int[]> textSegments,
            List<float[][]> mediaBlocks,
            List<int[]> mediaMropeGrids,
            List<Integer> mediaTemporalOffsets,
            int startPosition,
            int sequenceId) {
        Objects.requireNonNull(model, "model");
        Objects.requireNonNull(textSegments, "textSegments");
        Objects.requireNonNull(mediaBlocks, "mediaBlocks");
        if (startPosition < 0 || textSegments.size() != mediaBlocks.size() + 1) {
            throw new IllegalArgumentException("mixed embedding segment count mismatch");
        }
        if (mediaMropeGrids != null && mediaMropeGrids.size() != mediaBlocks.size()) {
            throw new IllegalArgumentException("media M-RoPE grid count mismatch");
        }
        if (mediaTemporalOffsets != null && mediaTemporalOffsets.size() != mediaBlocks.size()) {
            throw new IllegalArgumentException("media temporal offset count mismatch");
        }
        // Hybrid GGUF: do not construct Qwen3-VL Transformer weights merely
        // to compose actual text and vision embeddings.
        if (KAIQwen35HybridProfile.matches(model.architecture()))
            return composeHybrid(model, textSegments, mediaBlocks, mediaMropeGrids,
                    mediaTemporalOffsets, startPosition, sequenceId);
        KAILlamaForwardWeights weights = KAIBasicForwardInferenceEngine.sharedWeightsForCudaPreload(model);
        int baseWidth = weights.config().embeddingSize();
        int deepWidth = weights.config().multimodalInputWidth();
        int width = baseWidth;
        for (float[][] media : mediaBlocks) {
            if (media == null || media.length == 0) continue;
            int mw = media[0] == null ? -1 : media[0].length;
            if (mw != baseWidth && mw != deepWidth) {
                throw new IllegalArgumentException("media embedding width=" + mw
                        + " expectedBase=" + baseWidth + " expectedDeepstack=" + deepWidth);
            }
            if (mw == deepWidth) width = deepWidth;
        }

        int total = 0;
        for (int[] segment : textSegments) total = Math.addExact(total, segment.length);
        for (float[][] media : mediaBlocks) total = Math.addExact(total, media.length);
        if (total <= 0) throw new IllegalArgumentException("mixed embedding batch is empty");

        KAILlamaBatch batch = new KAILlamaBatch(total, width, 1);
        int physicalPosition = startPosition;
        int logicalPosition = startPosition;
        int emitted = 0;
        for (int s = 0; s < textSegments.size(); s++) {
            int[] tokenIds = textSegments.get(s);
            for (int tokenId : tokenIds) {
                if (tokenId < 0 || tokenId >= weights.config().vocabSize()) {
                    throw new IllegalArgumentException("token outside vocabulary: " + tokenId);
                }
                float[] token = weights.tokenEmbedding().row(tokenId);
                float[] row;
                if (width == baseWidth) row = token;
                else {
                    row = new float[width];
                    System.arraycopy(token, 0, row, 0, baseWidth);
                }
                emitted++;
                int[] rope = {logicalPosition, logicalPosition, logicalPosition, logicalPosition};
                batch.addEmbeddingMrope(row, physicalPosition++, rope, sequenceId, emitted == total);
                logicalPosition++;
            }
            if (s < mediaBlocks.size()) {
                float[][] media = mediaBlocks.get(s);
                int[] grid = mediaMropeGrids == null ? null : mediaMropeGrids.get(s);
                boolean mrope = grid != null && grid.length >= 2 && grid[0] > 0 && grid[1] > 0;
                int nx = mrope ? grid[0] : 0;
                int ny = mrope ? grid[1] : 0;
                if (mrope && media.length != Math.multiplyExact(nx, ny)) {
                    throw new IllegalArgumentException("media M-RoPE grid=" + nx + "x" + ny
                            + " embeddings=" + media.length);
                }
                Integer temporalOffset = mediaTemporalOffsets == null ? null : mediaTemporalOffsets.get(s);
                if (temporalOffset != null && !mrope) {
                    throw new IllegalArgumentException("temporal offset requires a valid M-RoPE grid");
                }
                int mediaPos0 = logicalPosition;
                int temporalPos0 = temporalOffset == null ? mediaPos0
                        : KAIMropeTemporalCoordinates.temporalPosition(mediaPos0, temporalOffset);
                for (int i = 0; i < media.length; i++) {
                    float[] embedding = media[i];
                    if (embedding == null || (embedding.length != baseWidth && embedding.length != width)) {
                        throw new IllegalArgumentException("media embedding width="
                                + (embedding == null ? -1 : embedding.length) + " batchWidth=" + width);
                    }
                    float[] row = embedding;
                    if (embedding.length != width) {
                        row = new float[width];
                        System.arraycopy(embedding, 0, row, 0, embedding.length);
                    }
                    emitted++;
                    if (mrope) {
                        // libmtmd MTMD_POS_TYPE_MROPE: t=pos0, x=pos0+i%nx,
                        // y=pos0+i/nx, z=0. The logical cursor advances by
                        // max(nx,ny), not by the number of image embeddings.
                        int[] rope = KAIMropeTemporalCoordinates.imagePatchPosition(
                                mediaPos0, temporalPos0, nx, ny, i);
                        batch.addEmbeddingMrope(row, physicalPosition++, rope, sequenceId, emitted == total);
                    } else {
                        int[] rope = {logicalPosition, logicalPosition, logicalPosition, logicalPosition};
                        batch.addEmbeddingMrope(row, physicalPosition++, rope, sequenceId, emitted == total);
                        logicalPosition++;
                    }
                }
                if (mrope) logicalPosition = KAIMropeTemporalCoordinates.nextLogicalPosition(
                        mediaPos0, temporalPos0, nx, ny);
            }
        }
        return batch;
    }
    /**
     * Qwen3.5 GGUF composition: uses the original quantized text embeddings,
     * the *actual* visual projector output, and the same KAILlamaBatch M-RoPE
     * coordinates used by the production mixed-input entry point. No fake
     * visual tokens and no Qwen3-VL decoder weights are created here.
     */
    private static KAILlamaBatch composeHybrid(KAILlamaModel model,
            List<int[]> textSegments, List<float[][]> mediaBlocks,
            List<int[]> mediaGrids, List<Integer> temporalOffsets,
            int startPosition, int sequenceId) {
        if (startPosition < 0 || sequenceId != 0)
            throw new IllegalArgumentException("QWEN35_MEDIA_SINGLE_SEQUENCE_ONLY");
        KAILlamaWeightMatrix embeddings=KAILlamaWeightMatrix.fromModel(model,"token_embd.weight");
        int width=model.embeddingSize();
        if (embeddings.cols()!=width || embeddings.rows()!=model.vocab().size())
            throw new IllegalArgumentException("QWEN35_MEDIA_TOKEN_EMBEDDING_GEOMETRY");
        int total=0;
        for (int[] segment:textSegments) {
            if (segment==null) throw new IllegalArgumentException("QWEN35_MEDIA_TEXT_SEGMENT_NULL");
            total=Math.addExact(total,segment.length);
            for (int token:segment) if (token<0 || token>=embeddings.rows())
                throw new IllegalArgumentException("QWEN35_MEDIA_TOKEN_OUT_OF_VOCAB");
        }
        for(int j=0;j<mediaBlocks.size();j++) {
            float[][] image=Objects.requireNonNull(mediaBlocks.get(j),"visual embeddings");
            if(image.length==0)throw new IllegalArgumentException("QWEN35_MEDIA_EMPTY_PROJECTOR_OUTPUT");
            total=Math.addExact(total,image.length);
            int[] grid=mediaGrids==null?null:mediaGrids.get(j);
            if(grid==null || grid.length<2 || grid[0]<1 || grid[1]<1
                    || Math.multiplyExact(grid[0],grid[1])!=image.length)
                throw new IllegalArgumentException("QWEN35_MEDIA_PROJECTOR_GRID_MISMATCH");
            for(float[] vector:image) {
                if(vector==null || vector.length!=width)
                    throw new IllegalArgumentException("QWEN35_MEDIA_PROJECTOR_WIDTH_MISMATCH");
                for(float v:vector) if(!Float.isFinite(v))
                    throw new IllegalArgumentException("QWEN35_MEDIA_PROJECTOR_NONFINITE");
            }
        }
        if(total<1)throw new IllegalArgumentException("QWEN35_MEDIA_EMPTY_BATCH");
        KAILlamaBatch batch=new KAILlamaBatch(total,width,1);
        int physical=startPosition, logical=startPosition, count=0;
        for(int j=0;j<textSegments.size();j++) {
            for(int token:textSegments.get(j)) {
                float[] vector=embeddings.row(token);
                int[] axes={logical,logical,logical,logical};
                batch.addEmbeddingMrope(vector,physical++,axes,sequenceId,++count==total);
                logical++;
            }
            if(j==mediaBlocks.size())break;
            float[][] image=mediaBlocks.get(j);
            int[] grid=mediaGrids.get(j);
            int nx=grid[0],ny=grid[1],base=logical;
            Integer temporal=temporalOffsets==null?null:temporalOffsets.get(j);
            int temporalStart=temporal==null?base:
                    KAIMropeTemporalCoordinates.temporalPosition(base,temporal);
            for(int k=0;k<image.length;k++) {
                int[] axes=KAIMropeTemporalCoordinates.imagePatchPosition(
                        base,temporalStart,nx,ny,k);
                batch.addEmbeddingMrope(image[k],physical++,axes,sequenceId,++count==total);
            }
            logical=KAIMropeTemporalCoordinates.nextLogicalPosition(
                    base,temporalStart,nx,ny);
        }
        return batch;
    }

}
