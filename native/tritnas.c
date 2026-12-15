#include "tritnas.h"
#include <math.h>
uint32_t tnas_abi_version(void) { return 0x00010000u; }
int tnas_matvec(const uint8_t *p, size_t bytes, const float *s,
                const float *x, float *y, size_t rows, size_t cols) {
    static const unsigned pow3[5]={1,3,9,27,81};
    if (!p||!s||!x||!y||!rows||!cols||rows>SIZE_MAX/cols) return -1;
    size_t n=rows*cols;
    if(bytes!=n/5+(n%5!=0)) return -1;
    for(size_t k=0;k<bytes;k++) if(p[k]>=243) return -1;
    if(n%5) for(size_t k=n%5;k<5;k++)
        if((p[bytes-1]/pow3[k])%3!=1) return -1;
    for(size_t j=0;j<cols;j++) if(!isfinite(x[j])) return -1;
    for(size_t i=0;i<rows;i++) if(!isfinite(s[i])||s[i]<=0) return -1;
    for(size_t i=0;i<rows;i++){
        float acc=0;
        for(size_t j=0;j<cols;j++){
            size_t k=i*cols+j;
            unsigned q=(p[k/5]/pow3[k%5])%3;
            if(q==2) acc+=x[j];
            else if(q==0) acc-=x[j];
        }
        y[i]=acc*s[i];
    }
    return 0;
}
