// Packed dense matrices (lossless): E4M3 weights with one power-of-two scale per 32 weights along the inputs, 12 % smaller (22 Dec, format 2).
// 1. Every group of 32 weights is multiplied by 2^d (its scale divided by the same) so that its largest exponent is 15 (14 if a weight would become NaN), as far as the scale stays >= SB. After that 98.9 % of the weights have an exponent of 8 to 15: bit 6 of the byte is 1 and need not be stored.
// 2. A block is 16 outputs x one segment of L inputs (ST stages of 128). Per stage a lane holds two groups (rows g and g + 8, inputs q * 32 ...; lane = 4 g + q) of 8 words; 7 words are stored,
//    bit 6 of every byte of words 0..6 carries bits 0..5 and 7 of word 7. The stream of a lane (14 words per stage) lies so that word w is at (w / 8) * 1024 + lane * 32 + (w % 8) * 4, a rest of 4 or 6 words behind it with 16 and 8 bytes per lane.
// 3. The other 1.1 % (exponent below 8) stand in a list per block: position counts from 0; byte 0..254 = go on by that much and change bit 6 of the weight there; 255 = go on by 255, nothing else (also the filler). LB bytes per lane (8 at lane * 8, 4 more at 256 + lane * 4), lanes one after the other.
//    Position = ((stage * 64 + lane * 2 + half) << 5) | (8 * byte of the word + word).
// 4. Scales minus SB as 4 bits. ROW (kernels with the mxfp8 mma, every lane needs the four groups of one row): row, stage, group. Otherwise (bf16 mma, a lane needs the scales of its own two groups): lane, stage, half.
// Order in memory: all main parts, all lists, all scales. Blocks: row group * segments + segment.
#pragma once
#include <cstdint>
#ifdef __CUDACC__
#define PKI static __host__ __device__ __forceinline__
#else
#define PKI static inline
#endif
namespace pkf {
typedef unsigned long long u64; typedef uint32_t u32;
constexpr int SB = 107; constexpr u32 B6 = 0x40404040u;
template <int K_, int N_, int L_, int LB_, bool ROW_> struct Fmt { static constexpr int K = K_, N = N_, L = L_, LB = LB_, ST = L_ / 128, NSEG = K_ / L_, NB = N_ / 16 * (K_ / L_), WD = 14 * ST, NV = WD / 8, R = WD % 8; static constexpr bool ROW = ROW_;
    static constexpr u64 MAIN = (u64)ST * 1792, LIST = 32 * LB_, SCAL = ST * 32, OL = MAIN * NB, OS = OL + LIST * NB, BYTES = OS + SCAL * NB; static_assert(L_ % 128 == 0 && (R == 0 || R == 4 || R == 6) && (LB_ == 8 || LB_ == 12), ""); };
typedef Fmt<5120, 1792, 1024, 8, true> D; typedef Fmt<1280, 32768, 1280, 12, true> Q; typedef Fmt<4096, 8192, 512, 8, false> A; typedef Fmt<8192, 5120, 1024, 8, false> O; typedef Fmt<5120, 4608, 640, 8, false> S; typedef Fmt<2304, 5120, 1152, 12, false> T;
template <class F> PKI u32 place(int w, int lane) { return w < F::NV * 8 ? (w >> 3) * 1024 + lane * 32 + (w & 7) * 4 : w < F::NV * 8 + 4 ? F::NV * 1024 + lane * 16 + (w & 3) * 4 : F::NV * 1024 + 512 + lane * 8 + (w & 1) * 4; }
PKI u32 lplace(int n, int lb) { const int l = n / lb, j = n % lb; return j < 8 ? l * 8 + j : 256 + l * 4 + (j - 8); }      // byte n of a list
PKI u64 scale_at(int K, int row, int k32) { return (u64)((row >> 7) * (K >> 7) + (k32 >> 2)) * 512 + (row & 31) * 16 + ((row >> 5) & 3) * 4 + (k32 & 3); }      // scale of the group (row, input k32 * 32) in the package's tiles
PKI int e4(uint8_t b) { return (b >> 3) & 15; }
PKI uint8_t twice(uint8_t b) { return e4(b) ? (uint8_t)(b + 8) : (uint8_t)((b & 0x80) | ((b & 7) << 1)); }     // exponent 0: a mantissa >= 4 becomes exponent 1 by itself
PKI int shift_of(const uint8_t* b, int s) {      // how often the group can be doubled
    int top = 0; for (int i = 0; i < 32; i++) if (e4(b[i]) > top) top = e4(b[i]);
    int d = 15 - top; if (d > 0) for (int i = 0; i < 32; i++) if (e4(b[i]) == top && (b[i] & 7) == 7) { d--; break; }
    if (top == 0) d = 0; if (d > s - SB) d = s - SB; return d < 0 ? 0 : d; }
template <class F> PKI void nib(int stage, int r16, int q, u32& at, int& sh) {      // scale of (stage, row in 16, group q): byte and shift inside the block's scale part
    if (F::ROW) { const int n = stage * 4 + q; at = n < 32 ? r16 * 16 + (n >> 1) : 256 + r16 * 4 + ((n - 32) >> 1); sh = (n & 1) * 4; }
    else { const int lane = (r16 & 7) * 4 + q; at = F::ST == 4 ? lane * 4 + stage : F::ST == 5 ? (stage < 4 ? lane * 4 + stage : 128 + lane) : (stage < 8 ? lane * 8 + stage : 256 + lane); sh = (r16 >> 3) * 4; } }
}
