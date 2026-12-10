package cl.mc3d.kai.llama;

/** Test workspace accounting without relying on a CUDA device. */
public final class KAICudaFp16BatchSizingSelfTest {
    private KAICudaFp16BatchSizingSelfTest(){}
    static void check(boolean v,String message){if(!v)throw new AssertionError(message);}
    public static void main(String[] args){
        int cases=0;
        for(int batch:new int[]{1,2,16,32,64,128}){
            long need=KAICudaFp16BatchSizing.workspaceBytes(batch,32,2624);
            int chosen=KAICudaFp16BatchSizing.choose(2322,32,2624,need,need,128);
            check(chosen==batch,"tile budget "+batch);cases++;
        }
        check(KAICudaFp16BatchSizing.choose(7,32,2624,1L<<30,1L<<30,128)==4,"limit by remaining");cases++;
        check(KAICudaFp16BatchSizing.choose(128,32,2624,0,0,128)==1,"minimum tile under pressure");cases++;
        long expected=64L*32*2624*2*Float.BYTES;
        check(KAICudaFp16BatchSizing.workspaceBytes(64,32,2624)==expected,"bytes both matrices");cases++;
        try{KAICudaFp16BatchSizing.choose(0,8,128,128L,128L,16);throw new AssertionError("invalid accepted");}
        catch(IllegalArgumentException expectedException){cases++;}
        System.out.println("KAICudaFp16BatchSizingSelfTest PASS cases="+cases);
    }
}
