// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors
#include "sosetta_accel.h"
#include <assert.h>
static int32_t dispatch(void *ctx, sosetta_accel_shape d, const float *a, const float *b, float *c, float alpha, float beta) {
    int *count=ctx;
    assert(d.m==1 && d.n==1 && d.k==2 && alpha==1 && beta==0);
    if (++*count==1) return 1;
    *c=a[0]*b[0]+a[1]*b[1];
    return 0;
}
void smoke(void) {
    sosetta_accel_shape d={1,1,2,2,1,1,0,0};
    const float a[]={1,2}, b[]={3,4}; float c[4]; int count=0;
    sosetta_accel_offload_ops ops={3,&count,dispatch};
    assert(sosetta_accel_sgemm(d,a,b,c,1,0,&ops)==0 && c[0]==11 && count==0);
    ops.min_macs=2;
    assert(sosetta_accel_sgemm(d,a,b,c,1,0,&ops)==0 && c[0]==11 && count==1);
    assert(sosetta_accel_bnns_matmul(d,a,b,b,c,&ops)==0 && c[0]==14 && count==2);
    assert(sosetta_accel_sgemm(d,NULL,NULL,c,0,2,&ops)==0 && c[0]==28 && count==2);
    assert(sosetta_accel_sgemm(d,NULL,b,c,1,0,NULL)==-1 && c[0]==28);
    const uint16_t h[]={0x3c00,0x4000}; uint16_t out;
    assert(sosetta_accel_hgemm(d,h,h,&out,1,0,1)==0 && out==0x4500);
    int32_t v,bias=9;const int8_t x[]={-2,3};const uint8_t y[]={7,8};
    sosetta_accel_quant q={&bias,1,2,3,-128,127,1,1};
    assert(sosetta_accel_igemm_s8(d,x,x,&v,&q)==0 && v==34);
    assert(sosetta_accel_igemm_u8(d,y,y,&v,NULL)==0 && v==113);
    sosetta_accel_cblas_sgemm(102,111,111,2,2,1,1,a,2,b,1,0,c,2);
    assert(c[0]==3 && c[1]==6 && c[2]==4 && c[3]==8);
    sosetta_accel_cblas_sgemm(101,112,111,1,1,2,1,a,1,b,1,0,c,1);
    assert(c[0]==11);
}
