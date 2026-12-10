package cl.mc3d.kai.llama;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import jdk.incubator.vector.ByteVector;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.IntVector;
import jdk.incubator.vector.LongVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

/**
 * V6.32.0 packed-native Q4_K Vector API kernel.
 *
 * The previous Vector candidate first dequantized 64 scalar values into a
 * float[] scratch area and only then used FloatVector. This implementation
 * keeps the Q4_K bytes packed until they are in SIMD registers: four/eight
 * scalar 64-bit loads assemble each packed chunk, ByteVector extracts the low
 * and high nibbles, widening converts them to float lanes, and scale/min plus
 * FMA are applied without an intermediate dequantized array.
 *
 * Accumulators stay vector-resident across the complete row and are reduced
 * only once at the end. No JDK internals are accessed here; jdk.incubator.vector
 * is an officially exported incubator API and therefore lives in normal src/.
 */
final class KAIQ4KVectorDirectKernel {
    private static final int PREFERRED_BITS = FloatVector.SPECIES_PREFERRED.vectorBitSize();
    private static final boolean USE_256 = PREFERRED_BITS >= 256;

    static final VectorSpecies<Float> FLOAT_SPECIES =
            USE_256 ? FloatVector.SPECIES_256 : FloatVector.SPECIES_128;
    private static final VectorSpecies<Integer> INT_SPECIES =
            USE_256 ? IntVector.SPECIES_256 : IntVector.SPECIES_128;
    private static final VectorSpecies<Byte> BYTE_SPECIES =
            USE_256 ? ByteVector.SPECIES_256 : ByteVector.SPECIES_128;
    private static final VectorSpecies<Long> LONG_SPECIES =
            USE_256 ? LongVector.SPECIES_256 : LongVector.SPECIES_128;

    static final int LANES = FLOAT_SPECIES.length();
    static final int VECTOR_BITS = FLOAT_SPECIES.vectorBitSize();
    static final int PACKED_BYTES_PER_VECTOR = BYTE_SPECIES.length();
    private static final int LONG_LANES = LONG_SPECIES.length();
    private static final int PACKED_CHUNKS_PER_GROUP = 32 / PACKED_BYTES_PER_VECTOR;
    private static final int WIDEN_PARTS = PACKED_BYTES_PER_VECTOR / LANES;

    private KAIQ4KVectorDirectKernel() { }

    static void dotRows(ByteBuffer source, int fromRow, int toRow, int cols,
                        float[] vector, float[] output) {
        for (int row = fromRow; row < toRow; row++) {
            output[row] = dotRow(source, row, cols, vector);
        }
    }

    static float dotRow(ByteBuffer source, int row, int cols, float[] vector) {
        int rowBytes = Math.toIntExact(KAIQ4_KCodec.rowBytes(cols));
        int base = Math.multiplyExact(row, rowBytes);
        boolean reverseLongBytes = source.order() != ByteOrder.nativeOrder();
        FloatVector lowAcc = FloatVector.zero(FLOAT_SPECIES);
        FloatVector highAcc = FloatVector.zero(FLOAT_SPECIES);

        for (int block = 0; block < cols / KAIQ4_KCodec.BLOCK_ELEMENTS; block++) {
            int offset = base + block * KAIQ4_KCodec.BLOCK_BYTES;
            int vectorOffset = block * KAIQ4_KCodec.BLOCK_ELEMENTS;
            float d = Float.float16ToFloat(source.getShort(offset));
            float dmin = Float.float16ToFloat(source.getShort(offset + 2));
            int scalesOffset = offset + 4;
            int qsOffset = offset + 16;

            for (int group = 0; group < 4; group++) {
                int sub0 = group << 1;
                int sub1 = sub0 + 1;
                float ds0 = d * KAIQ4_KCodec.scaleForVector(source, scalesOffset, sub0);
                float dm0 = dmin * KAIQ4_KCodec.minForVector(source, scalesOffset, sub0);
                float ds1 = d * KAIQ4_KCodec.scaleForVector(source, scalesOffset, sub1);
                float dm1 = dmin * KAIQ4_KCodec.minForVector(source, scalesOffset, sub1);
                int qbase = qsOffset + group * 32;
                int v0 = vectorOffset + sub0 * 32;
                int v1 = vectorOffset + sub1 * 32;

                for (int packedChunk = 0; packedChunk < PACKED_CHUNKS_PER_GROUP; packedChunk++) {
                    int packedOffset = qbase + packedChunk * PACKED_BYTES_PER_VECTOR;
                    LongVector rawLongs = LongVector.zero(LONG_SPECIES);
                    for (int lane = 0; lane < LONG_LANES; lane++) {
                        long word = source.getLong(packedOffset + (lane << 3));
                        if (reverseLongBytes) word = Long.reverseBytes(word);
                        rawLongs = rawLongs.withLane(lane, word);
                    }

                    ByteVector packed = rawLongs.reinterpretAsBytes();
                    ByteVector lowBytes = packed.and((byte) 0x0f);
                    ByteVector highBytes = packed.lanewise(VectorOperators.LSHR, 4)
                            .and((byte) 0x0f);
                    int vectorChunkBase = packedChunk * PACKED_BYTES_PER_VECTOR;

                    for (int part = 0; part < WIDEN_PARTS; part++) {
                        IntVector lowInts = (IntVector) lowBytes.convertShape(
                                VectorOperators.ZERO_EXTEND_B2I, INT_SPECIES, part);
                        IntVector highInts = (IntVector) highBytes.convertShape(
                                VectorOperators.ZERO_EXTEND_B2I, INT_SPECIES, part);
                        FloatVector lowQ = (FloatVector) lowInts.convertShape(
                                VectorOperators.I2F, FLOAT_SPECIES, 0);
                        FloatVector highQ = (FloatVector) highInts.convertShape(
                                VectorOperators.I2F, FLOAT_SPECIES, 0);

                        int laneOffset = vectorChunkBase + part * LANES;
                        FloatVector lowWeights = lowQ.mul(ds0).sub(dm0);
                        FloatVector highWeights = highQ.mul(ds1).sub(dm1);
                        FloatVector lowInput = FloatVector.fromArray(FLOAT_SPECIES, vector, v0 + laneOffset);
                        FloatVector highInput = FloatVector.fromArray(FLOAT_SPECIES, vector, v1 + laneOffset);
                        lowAcc = lowWeights.fma(lowInput, lowAcc);
                        highAcc = highWeights.fma(highInput, highAcc);
                    }
                }
            }
        }
        return lowAcc.reduceLanes(VectorOperators.ADD)
                + highAcc.reduceLanes(VectorOperators.ADD);
    }
}
