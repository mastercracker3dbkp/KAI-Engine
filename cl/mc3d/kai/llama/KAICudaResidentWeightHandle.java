package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaBuffer;

/** V6.32.0 metadata handle for one persistent mixed-Q resident weight. */
record KAICudaResidentWeightHandle(KAILlamaWeightMatrix matrix, PhoenixCudaBuffer buffer,
        KAITensorType type, int rows, int cols, long bytes, String backend) {
    KAICudaResidentWeightHandle {
        if(matrix==null||buffer==null||type==null||rows<=0||cols<=0||bytes<=0||backend==null) throw new IllegalArgumentException("invalid resident weight handle");
    }
    static KAICudaResidentWeightHandle of(KAILlamaWeightMatrix m,PhoenixCudaBuffer b){
        String backend=(m.type()==KAITensorType.Q4_K||m.type()==KAITensorType.Q6_K)?"OPTIMIZED_KQUANT":"ALLQ_SHARED_CONTEXT";
        return new KAICudaResidentWeightHandle(m,b,m.type(),m.rows(),m.cols(),b.byteSize(),backend);
    }
}
