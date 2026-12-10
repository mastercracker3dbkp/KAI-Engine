package cl.mc3d.kai.llama;

import java.util.Arrays;

/** Portable CPU-only regression for coordinates consumed by both CPU/CUDA. */
public final class KAIMropeTemporalCoordinatesSelfTest {
    private KAIMropeTemporalCoordinatesSelfTest() { }

    public static void main(String[] args) {
        expect(new int[]{10,10,10,0}, KAIMropeTemporalCoordinates.imagePatchPosition(10,10,2,2,0));
        expect(new int[]{10,11,11,0}, KAIMropeTemporalCoordinates.imagePatchPosition(10,10,2,2,3));
        expect(new int[]{16,10,10,0}, KAIMropeTemporalCoordinates.imagePatchPosition(10,16,2,2,0));
        expect(new int[]{24,18,19,0}, KAIMropeTemporalCoordinates.imagePatchPosition(18,24,2,2,2));
        check(KAIMropeTemporalCoordinates.nextLogicalPosition(10,10,2,2)==12,"legacy cursor");
        check(KAIMropeTemporalCoordinates.nextLogicalPosition(10,16,2,2)==18,"temporal cursor");
        check(KAIMropeTemporalCoordinates.temporalPosition(10,6)==16,"temporal offset");
        throwsError(()->KAIMropeTemporalCoordinates.temporalPosition(10,-1));
        throwsError(()->KAIMropeTemporalCoordinates.imagePatchPosition(10,16,2,2,4));
        throwsError(()->KAIMropeTemporalCoordinates.imagePatchPosition(10,16,0,2,0));
        throwsError(()->KAIMropeTemporalCoordinates.temporalPosition(Integer.MAX_VALUE,1));
        System.out.println("KAIMropeTemporalCoordinatesSelfTest PASS");
    }
    private static void expect(int[] expected,int[] actual) {check(Arrays.equals(expected,actual),Arrays.toString(actual));}
    private static void check(boolean pass,String message) {if(!pass) throw new AssertionError(message);}
    private static void throwsError(Runnable r){try{r.run();throw new AssertionError("expected exception");}catch(IllegalArgumentException|ArithmeticException expected){}}
}
