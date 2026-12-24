"""Experimental ESP32-S3 fixed-width dictionary-dot batching.

Emit one loop over dictionary rows with input Q-registers held across rows.
All vector loads are within full live tiles; unsupported widths and unaligned
inputs fall back to the existing dot path. S3 instruction sequence follows the
public ESP32-S3 SIMD ACCX ISA, using the same two-cycle read delay as ESP-NN.
No on-target performance claim until measured.
"""

def batch_helper(block, *, name="sn_pair_batch", wide=False, partial=True):
    lines=[f'static inline void {name}(const int8_t*w,const int8_t*x,int32_t*d,unsigned count,unsigned width){{',
           '#if defined(SEEDNET_ESP32S3_BATCH_DOT) && defined(__XTENSA__)']
    for width in ((16,32,64,128) if wide else (16,32,64)):
        # For a partial tile, each next row must skip unused stored weights.
        if width>block or (not partial and width!=block):continue
        n=width//16
        lines += [f' if(width=={width} && count && !(((uintptr_t)w|(uintptr_t)x)&15u)){{',
                  '  const int8_t*wx=w; const int8_t*xx=x; int32_t*dd=d; unsigned rows=count; int32_t acc;',
                  '  __asm__ volatile(']
        emit=lambda asm:'   "'+asm+'\\n\\t"'
        held=min(n,6)
        for j in range(held):lines.append(emit(f'ee.vld.128.ip q{j}, %[x], 16'))
        lines.extend([emit('1:'),emit('ee.zero.accx')])
        if n<=4:
            for j in range(n):
                lines.extend([emit('ee.vld.128.ip q4, %[w], 16'),emit(f'ee.vmulas.s8.accx q{j}, q4')])
        else:
            # 128-byte row: keep six input vectors; reload only the last two.
            for j in range(n):
                if j>=held:lines.append(emit('ee.vld.128.ip q6, %[x], 16'))
                lines.extend([emit('ee.vld.128.ip q7, %[w], 16'),emit(f'ee.vmulas.s8.accx q{min(j,6)}, q7')])
            lines.append(emit('addi %[x], %[x], -32'))
        # immediate valid for block<=128 and subtract width>=16
        if block!=width:lines.append(emit(f'addi %[w], %[w], {block-width}'))
        lines.extend(emit(i) for i in ('nop','nop','rur.accx_0 %[acc]','s32i %[acc], %[d], 0','addi %[d], %[d], 4','addi %[n], %[n], -1','bnez %[n], 1b'))
        lines += ['   : [x] "+&r"(xx), [w] "+&r"(wx), [d] "+&r"(dd), [n] "+&r"(rows), [acc] "=&r"(acc) : : "memory");',
                  '  return;',' }']
    lines += ['#endif',f' for(unsigned t=0;t<count;t++)d[t]=sn_pair_dot(w+t*{block},x,width);','}']
    return lines
