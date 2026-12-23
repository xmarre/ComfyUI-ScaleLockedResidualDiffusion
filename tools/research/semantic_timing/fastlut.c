// Exact 256-entry table decode of 8-bit weights to 16-bit floats (AVX-512 VBMI).
#include <immintrin.h>
#include <stdint.h>
#include <stddef.h>
void lut16(const uint8_t *src, uint16_t *dst, size_t n, const uint16_t *lut) {
  uint8_t lo[256], hi[256];
  for (int i = 0; i < 256; i++) { lo[i] = lut[i] & 255; hi[i] = lut[i] >> 8; }
  __m512i l0=_mm512_loadu_si512(lo),l1=_mm512_loadu_si512(lo+64),l2=_mm512_loadu_si512(lo+128),l3=_mm512_loadu_si512(lo+192);
  __m512i h0=_mm512_loadu_si512(hi),h1=_mm512_loadu_si512(hi+64),h2=_mm512_loadu_si512(hi+128),h3=_mm512_loadu_si512(hi+192);
  size_t v = n / 64;
  #pragma omp parallel for schedule(static)
  for (size_t b = 0; b < v; b++) {
    __m512i x = _mm512_loadu_si512(src + 64*b); __mmask64 m = _mm512_movepi8_mask(x);
    __m512i L = _mm512_mask_blend_epi8(m, _mm512_permutex2var_epi8(l0,x,l1), _mm512_permutex2var_epi8(l2,x,l3));
    __m512i H = _mm512_mask_blend_epi8(m, _mm512_permutex2var_epi8(h0,x,h1), _mm512_permutex2var_epi8(h2,x,h3));
    __m512i a = _mm512_or_si512(_mm512_cvtepu8_epi16(_mm512_castsi512_si256(L)), _mm512_slli_epi16(_mm512_cvtepu8_epi16(_mm512_castsi512_si256(H)),8));
    __m512i c = _mm512_or_si512(_mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(L,1)), _mm512_slli_epi16(_mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(H,1)),8));
    _mm512_storeu_si512(dst + 64*b, a); _mm512_storeu_si512(dst + 64*b + 32, c);
  }
  for (size_t i = v*64; i < n; i++) dst[i] = lut[src[i]];
}
