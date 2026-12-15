#include "tritnas.h"
#include <math.h>
int main(void){
    /* q=[1,-1,0,1,0], second row shares byte with first for cols=3 */
    const uint8_t p[]={2+0*3+1*9+2*27+1*81, 0+1*3+1*9+1*27+1*81};
    float x[]={4,7,2}, s[]={1,2}, y[2]={0,0};
    if(tnas_abi_version()!=0x00010000u) return 1;
    if(tnas_matvec(p,2,s,x,y,2,3)!=0) return 2;
    if(fabsf(y[0]+3)>1e-6f||fabsf(y[1]-4)>1e-6f) return 3;
    if(tnas_matvec(p,1,s,x,y,2,3)==0) return 4;
    return 0;
}
