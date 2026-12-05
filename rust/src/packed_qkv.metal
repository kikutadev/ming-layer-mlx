uint row = threadgroup_position_in_grid.x;
    uint j = thread_position_in_threadgroup.x;
    uint kind = row % 3;
    uint h = (row / 3) % H;
    uint l = (row / (3 * H)) % L;
    uint b = row / (3 * H * L);
    uint i = ((b * L + l) * 3 * H + kind * H + h) * 128 + 2*j;
    uint o = ((b * H + h) * L + l) * 128 + 2*j;
    if (kind == 2) {
        vo[o] = x[i]; vo[o+1] = x[i+1]; return;
    }
    float x0 = static_cast<float>(x[i]);
    float x1 = static_cast<float>(x[i+1]);
    float ss = simd_sum(x0*x0+x1*x1);
    threadgroup float part[2];
    if (thread_index_in_simdgroup == 0) part[simdgroup_index_in_threadgroup] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = metal::rsqrt((part[0]+part[1])/128.0f+eps[0]);
    bfloat16_t w0 = kind == 0 ? qw[2*j] : kw[2*j];
    bfloat16_t w1 = kind == 0 ? qw[2*j+1] : kw[2*j+1];
    bfloat16_t n0 = static_cast<bfloat16_t>(x0*r)*w0;
    bfloat16_t n1 = static_cast<bfloat16_t>(x1*r)*w1;
    float y0=static_cast<float>(n0), y1=static_cast<float>(n1);
    float c=cosv[l*64+j], s=sinv[l*64+j];
    bfloat16_t z0=static_cast<bfloat16_t>(y0*c-y1*s);
    bfloat16_t z1=static_cast<bfloat16_t>(y0*s+y1*c);
    if (kind == 0) { qo[o]=z0; qo[o+1]=z1; }
    else { ko[o]=z0; ko[o+1]=z1; }
