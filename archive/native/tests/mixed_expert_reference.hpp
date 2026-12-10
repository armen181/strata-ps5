// SPDX-License-Identifier: MIT
// Scalar oracle for the actual IQ2_XS pack's routed-expert formats.
// Include ggml-common.h's declarations and codebooks before this header.
#pragma once
#include <cmath>
#include <cstring>

namespace mixed_reference {
inline double half(uint16_t h) {
    const unsigned e=(h>>10)&31, m=h&1023;
    const double magnitude = e == 31 ? (m ? NAN : INFINITY) : e ? std::ldexp(1.0+m/1024.0,int(e)-15) : std::ldexp(double(m),-24);
    return h&0x8000 ? -magnitude : magnitude;
}
inline bool weight(const uint8_t* row, unsigned type, unsigned col, double& value) {
    const unsigned j=col%256, group=j/8;
    if (type == 21) {
        block_iq3_s b;std::memcpy(&b,row+(col/256)*sizeof(b),sizeof(b));
        const unsigned index=b.qs[j/4] | (((b.qh[j/32]>>((j%32)/4))&1)<<8);
        const auto grid=iq3s_grid[index];
        const unsigned scale=(b.scales[j/64]>>(4*((j/32)%2)))&15;
        value=half(b.d)*(2*scale+1)*((grid>>(8*(j%4)))&255)*((b.signs[group]&(1<<(j%8))) ? -1 : 1);
        return true;
    }
    if (type == 23) {
        block_iq4_xs b;std::memcpy(&b,row+(col/256)*sizeof(b),sizeof(b));
        const unsigned group32=j/32;
        const int scale=int(((b.scales_l[group32/2]>>(4*(group32%2)))&15)|(((b.scales_h>>(2*group32))&3)<<4))-32;
        const auto code=(b.qs[16*group32+j%16]>>(4*((j%32)/16)))&15;
        value=half(b.d)*scale*kvalues_iq4nl[code];
        return true;
    }
    if (type == 14) {
        block_q6_K b;std::memcpy(&b,row+(col/256)*sizeof(b),sizeof(b));
        const unsigned chunk=j/128, pos=j%128, part=pos/32, lane=pos%32;
        const unsigned low=(b.ql[chunk*64+(part%2)*32+lane]>>(4*(part/2)))&15;
        const unsigned high=(b.qh[chunk*32+lane]>>(2*part))&3;
        value=half(b.d)*b.scales[chunk*8+part*2+lane/16]*(int(low|(high<<4))-32);
        return true;
    }
    if (type == 8) {
        block_q8_0 b;std::memcpy(&b,row+(col/32)*sizeof(b),sizeof(b));
        value=half(b.d)*b.qs[col%32];return true;
    }
    if (type == 16) {
        block_iq2_xxs b; std::memcpy(&b,row+(col/256)*sizeof(b),sizeof(b));
        const auto* codes=reinterpret_cast<const uint8_t*>(b.qs)+8*(j/32);
        uint32_t packed; std::memcpy(&packed,codes+4,4);
        const auto grid=iq2xxs_grid[codes[(j%32)/8]];
        const auto signs=ksigns_iq2xs[(packed>>(7*((j%32)/8)))&127];
        value=half(b.d)*(2*(packed>>28)+1)*0.125*((grid>>(8*(j%8)))&255)*((signs&(1<<(j%8))) ? -1 : 1);
        return true;
    }
    if (type == 22) {
        block_iq2_s b; std::memcpy(&b,row+(col/256)*sizeof(b),sizeof(b));
        const unsigned index=b.qs[group] | (((b.qh[j/32]>>(2*(group%4)))&3)<<8);
        const auto grid=iq2s_grid[index];
        const unsigned scale=(b.scales[j/32]>>(4*((j/16)%2)))&15;
        value=half(b.d)*(2*scale+1)*0.125*((grid>>(8*(j%8)))&255)*((b.qs[32+group]&(1<<(j%8))) ? -1 : 1);
        return true;
    }
    if (type == 29) {
        block_iq1_m b; std::memcpy(&b,row+(col/256)*sizeof(b),sizeof(b));
        uint16_t sc[4]; std::memcpy(sc,b.scales,sizeof(sc));
        const uint16_t d=uint16_t((sc[0]>>12)|((sc[1]>>8)&0xf0)|((sc[2]>>4)&0xf00)|(sc[3]&0xf000));
        const unsigned qh=(b.qh[group/2]>>(4*(group%2)))&15, sub=j/16;
        const auto grid=iq1s_grid[b.qs[group] | ((qh&7)<<8)];
        const auto code=int8_t((grid>>(8*(j%8)))&255);
        const unsigned scale=(sc[sub/4]>>(3*(sub%4)))&7;
        value=half(d)*(2*scale+1)*(code+((qh&8) ? -0.125 : 0.125));
        return true;
    }
    if (type == 18) {
        // dequantize_row_iq3_xxs: d, 64 grid indices, 8 scale+sign words.
        block_iq3_xxs b; std::memcpy(&b,row+(col/256)*sizeof(b),sizeof(b));
        const unsigned ib32=j/32, l=(j%32)/8, k=j%8;
        uint32_t aux32; std::memcpy(&aux32,b.qs+64+4*ib32,4);
        const double db=half(b.d)*(0.5+(aux32>>28))*0.5;
        const uint8_t signs=ksigns_iq2xs[(aux32>>(7*l))&127];
        const auto* grid=reinterpret_cast<const uint8_t*>(iq3xxs_grid+b.qs[8*ib32+2*l+k/4]);
        value=db*grid[k%4]*((signs&kmask_iq2xs[k]) ? -1 : 1);
        return true;
    }
    if (type == 12 || type == 13) {
        // dequantize_row_q4_K / q5_K with get_scale_min_k4. Raw offsets: d 0,
        // dmin 2, scales 4..15, then (Q5_K) qh 16..47, qs 48..175 / (Q4_K) qs 16..143.
        const uint8_t* b=row+(col/256)*(type == 12 ? 144 : 176);
        uint16_t d,dmin; std::memcpy(&d,b,2); std::memcpy(&dmin,b+2,2);
        const uint8_t* q=b+4;
        const int is=int(2*(j/64)+(j%64)/32);
        unsigned sc,m;
        if (is<4) { sc=q[is]&63; m=q[is+4]&63; }
        else { sc=(q[is+4]&0xF)|((q[is-4]>>6)<<4); m=(q[is+4]>>4)|((q[is]>>6)<<4); }
        const unsigned l=j%32, shift=4*((j%64)/32);
        unsigned v;
        if (type == 12) v=(b[16+32*(j/64)+l]>>shift)&15;
        else v=((b[48+32*(j/64)+l]>>shift)&15)+((b[16+l]&(1u<<is)) ? 16 : 0);
        value=half(d)*sc*v-half(dmin)*m;
        return true;
    }
    if (type == 42) {
        const auto* b=row+(col/64)*18; uint16_t d; std::memcpy(&d,b,2);
        const int code=int((b[2+(col%64)/4]>>(2*(col%4)))&3)-1;
        value=half(d)*code;
        return true;
    }
    return false;
}
}
