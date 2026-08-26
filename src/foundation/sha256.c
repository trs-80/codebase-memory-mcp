/* SHA-256 per FIPS 180-4. Straightforward reference implementation; validated
 * against the NIST test vectors in tests/test_cli.c. */

#include "foundation/sha256.h"
#include "foundation/secure_random.h"

#include <string.h>

static const uint32_t K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

#define ROTR(x, n) (((x) >> (n)) | ((x) << (32 - (n))))
#define CH(x, y, z) (((x) & (y)) ^ (~(x) & (z)))
#define MAJ(x, y, z) (((x) & (y)) ^ ((x) & (z)) ^ ((y) & (z)))
#define EP0(x) (ROTR(x, 2) ^ ROTR(x, 13) ^ ROTR(x, 22))
#define EP1(x) (ROTR(x, 6) ^ ROTR(x, 11) ^ ROTR(x, 25))
#define SIG0(x) (ROTR(x, 7) ^ ROTR(x, 18) ^ ((x) >> 3))
#define SIG1(x) (ROTR(x, 17) ^ ROTR(x, 19) ^ ((x) >> 10))

/* Apple clang defines __ARM_FEATURE_SHA2 for arm64 by default, so darwin-arm64
 * takes the hardware path with no build-flag change. Linux arm64 needs
 * -march=...+crypto (or a runtime HWCAP probe) and otherwise compiles the
 * scalar path below, as does every non-ARM target. */
#if defined(__ARM_FEATURE_SHA2)
#define CBM_SHA256_ARM_CRYPTO 1
#include <arm_neon.h>
#endif

static void sha256_transform(cbm_sha256_ctx *c, const uint8_t *data) {
    uint32_t m[64];
    for (int i = 0, j = 0; i < 16; i++, j += 4) {
        m[i] = ((uint32_t)data[j] << 24) | ((uint32_t)data[j + 1] << 16) |
               ((uint32_t)data[j + 2] << 8) | (uint32_t)data[j + 3];
    }
    for (int i = 16; i < 64; i++) {
        m[i] = SIG1(m[i - 2]) + m[i - 7] + SIG0(m[i - 15]) + m[i - 16];
    }

    uint32_t a = c->state[0], b = c->state[1], cc = c->state[2], d = c->state[3];
    uint32_t e = c->state[4], f = c->state[5], g = c->state[6], h = c->state[7];

    for (int i = 0; i < 64; i++) {
        uint32_t t1 = h + EP1(e) + CH(e, f, g) + K[i] + m[i];
        uint32_t t2 = EP0(a) + MAJ(a, b, cc);
        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = cc;
        cc = b;
        b = a;
        a = t1 + t2;
    }

    c->state[0] += a;
    c->state[1] += b;
    c->state[2] += cc;
    c->state[3] += d;
    c->state[4] += e;
    c->state[5] += f;
    c->state[6] += g;
    c->state[7] += h;
}

/* Compress `nblocks` whole 64-byte blocks. Only the bulk path routes here; the
 * padding block in cbm_sha256_final and the partial-block top-up in
 * cbm_sha256_update stay on sha256_transform above. Keeping the scalar
 * compression on those two callers is deliberate: it is always compiled and
 * always exercised, and cli_sha256_update_is_independent_of_chunking then
 * becomes a differential test between the two implementations, because feeding
 * one message in 1-byte chunks drives it entirely through sha256_transform
 * while feeding it whole drives it through here.
 *
 * On ARMv8 targets advertising the SHA-2 extension this runs on the CPU's
 * SHA-256 instructions: 2726 vs 444 MB/s over 304 MiB on an M-series Mac, 6.1x.
 * The digest is bit-identical by construction — the instructions implement the
 * FIPS 180-4 compression function itself, so this is the same algorithm, not a
 * platform-specific hash. sha256.h's promise that release verification never
 * depends on a platform crypto library is untouched. */
#if defined(CBM_SHA256_ARM_CRYPTO)

/* Four rounds that also extend the message schedule (rounds 0-47). */
#define CBM_SHA256_SCHED(MA, MB, MC, MD, TCUR, TNEXT, KIDX) \
    do {                                                    \
        (MA) = vsha256su0q_u32((MA), (MB));                 \
        tmp2 = state0;                                      \
        (TNEXT) = vaddq_u32((MB), vld1q_u32(&K[(KIDX)]));   \
        state0 = vsha256hq_u32(state0, state1, (TCUR));     \
        state1 = vsha256h2q_u32(state1, tmp2, (TCUR));      \
        (MA) = vsha256su1q_u32((MA), (MC), (MD));           \
    } while (0)

/* Four rounds with no schedule extension left to do (rounds 48-59). */
#define CBM_SHA256_ROUNDS(MB, TCUR, TNEXT, KIDX)          \
    do {                                                  \
        tmp2 = state0;                                    \
        (TNEXT) = vaddq_u32((MB), vld1q_u32(&K[(KIDX)])); \
        state0 = vsha256hq_u32(state0, state1, (TCUR));   \
        state1 = vsha256h2q_u32(state1, tmp2, (TCUR));    \
    } while (0)

static void sha256_compress_blocks(cbm_sha256_ctx *c, const uint8_t *data, size_t nblocks) {
    uint32x4_t state0 = vld1q_u32(&c->state[0]);
    uint32x4_t state1 = vld1q_u32(&c->state[4]);

    while (nblocks--) {
        const uint32x4_t abef_save = state0;
        const uint32x4_t cdgh_save = state1;

        /* Big-endian load: vrev32q_u8 is the byte swap the scalar path spells
         * out as data[j] << 24 | ... */
        uint32x4_t msg0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data)));
        uint32x4_t msg1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 16)));
        uint32x4_t msg2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 32)));
        uint32x4_t msg3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 48)));
        uint32x4_t tmp0 = vaddq_u32(msg0, vld1q_u32(&K[0]));
        uint32x4_t tmp1;
        uint32x4_t tmp2;

        CBM_SHA256_SCHED(msg0, msg1, msg2, msg3, tmp0, tmp1, 4);
        CBM_SHA256_SCHED(msg1, msg2, msg3, msg0, tmp1, tmp0, 8);
        CBM_SHA256_SCHED(msg2, msg3, msg0, msg1, tmp0, tmp1, 12);
        CBM_SHA256_SCHED(msg3, msg0, msg1, msg2, tmp1, tmp0, 16);
        CBM_SHA256_SCHED(msg0, msg1, msg2, msg3, tmp0, tmp1, 20);
        CBM_SHA256_SCHED(msg1, msg2, msg3, msg0, tmp1, tmp0, 24);
        CBM_SHA256_SCHED(msg2, msg3, msg0, msg1, tmp0, tmp1, 28);
        CBM_SHA256_SCHED(msg3, msg0, msg1, msg2, tmp1, tmp0, 32);
        CBM_SHA256_SCHED(msg0, msg1, msg2, msg3, tmp0, tmp1, 36);
        CBM_SHA256_SCHED(msg1, msg2, msg3, msg0, tmp1, tmp0, 40);
        CBM_SHA256_SCHED(msg2, msg3, msg0, msg1, tmp0, tmp1, 44);
        CBM_SHA256_SCHED(msg3, msg0, msg1, msg2, tmp1, tmp0, 48);
        CBM_SHA256_ROUNDS(msg1, tmp0, tmp1, 52);
        CBM_SHA256_ROUNDS(msg2, tmp1, tmp0, 56);
        CBM_SHA256_ROUNDS(msg3, tmp0, tmp1, 60);
        /* Final four rounds: nothing left to preload. */
        tmp2 = state0;
        state0 = vsha256hq_u32(state0, state1, tmp1);
        state1 = vsha256h2q_u32(state1, tmp2, tmp1);

        state0 = vaddq_u32(state0, abef_save);
        state1 = vaddq_u32(state1, cdgh_save);
        data += 64;
    }

    vst1q_u32(&c->state[0], state0);
    vst1q_u32(&c->state[4], state1);
}

#undef CBM_SHA256_SCHED
#undef CBM_SHA256_ROUNDS

#else

static void sha256_compress_blocks(cbm_sha256_ctx *c, const uint8_t *data, size_t nblocks) {
    while (nblocks--) {
        sha256_transform(c, data);
        data += 64;
    }
}

#endif

void cbm_sha256_init(cbm_sha256_ctx *c) {
    c->bitlen = 0;
    c->buflen = 0;
    c->state[0] = 0x6a09e667;
    c->state[1] = 0xbb67ae85;
    c->state[2] = 0x3c6ef372;
    c->state[3] = 0xa54ff53a;
    c->state[4] = 0x510e527f;
    c->state[5] = 0x9b05688c;
    c->state[6] = 0x1f83d9ab;
    c->state[7] = 0x5be0cd19;
}

void cbm_sha256_update(cbm_sha256_ctx *c, const void *data, size_t len) {
    /* A NULL pointer with a zero length is a documented input (see the HMAC
     * contract in sha256.h). Return before any memcpy: memcpy(dst, NULL, 0) is
     * undefined behavior and UBSan flags it, even though it copies nothing. */
    if (len == 0) {
        return;
    }
    const uint8_t *p = (const uint8_t *)data;

    /* Top up a partial block first, so the bulk loop below only ever sees
     * whole blocks. */
    if (c->buflen) {
        size_t need = 64 - c->buflen;
        size_t take = len < need ? len : need;
        memcpy(c->buf + c->buflen, p, take);
        c->buflen += take;
        p += take;
        len -= take;
        if (c->buflen == 64) {
            sha256_transform(c, c->buf);
            c->bitlen += 512;
            c->buflen = 0;
        }
    }

    /* Compress whole blocks straight out of the caller's buffer. The previous
     * form copied one byte at a time into c->buf and tested for a full block on
     * every byte, which cost more than the compression it was feeding: on a
     * 304 MB image that is 304M branch-and-store iterations, and it profiled at
     * 20.4% of total time against sha256_transform's 79.5%.
     *
     * `p` carries no alignment requirement on either compression path:
     * sha256_transform reads its input bytewise, and the ARM path loads with
     * vld1q_u8, which permits unaligned addresses. Do not "improve" either into
     * a uint32_t load through a cast — that would impose 4-byte alignment on
     * every caller's buffer and is undefined behavior besides. */
    size_t whole_blocks = len / 64;
    if (whole_blocks) {
        sha256_compress_blocks(c, p, whole_blocks);
        c->bitlen += (uint64_t)whole_blocks * 512;
        p += whole_blocks * 64;
        len -= whole_blocks * 64;
    }

    /* Buffer the tail. c->buflen is necessarily 0 here whenever len > 0. */
    if (len) {
        memcpy(c->buf + c->buflen, p, len);
        c->buflen += len;
    }
}

void cbm_sha256_final(cbm_sha256_ctx *c, uint8_t out[CBM_SHA256_DIGEST_LEN]) {
    c->bitlen += (uint64_t)c->buflen * 8;

    size_t i = c->buflen;
    c->buf[i++] = 0x80; /* append the '1' bit + zero padding */
    if (i > 56) {
        while (i < 64) {
            c->buf[i++] = 0;
        }
        sha256_transform(c, c->buf);
        i = 0;
    }
    while (i < 56) {
        c->buf[i++] = 0;
    }
    /* append the 64-bit big-endian message length */
    for (int j = 0; j < 8; j++) {
        c->buf[56 + j] = (uint8_t)(c->bitlen >> (56 - 8 * j));
    }
    sha256_transform(c, c->buf);

    for (int j = 0; j < 8; j++) {
        out[j * 4] = (uint8_t)(c->state[j] >> 24);
        out[j * 4 + 1] = (uint8_t)(c->state[j] >> 16);
        out[j * 4 + 2] = (uint8_t)(c->state[j] >> 8);
        out[j * 4 + 3] = (uint8_t)(c->state[j]);
    }
}

void cbm_sha256_hex(const void *data, size_t len, char out[CBM_SHA256_HEX_LEN + 1]) {
    uint8_t digest[CBM_SHA256_DIGEST_LEN];
    cbm_sha256_ctx c;
    cbm_sha256_init(&c);
    cbm_sha256_update(&c, data, len);
    cbm_sha256_final(&c, digest);

    static const char hex[] = "0123456789abcdef";
    for (int i = 0; i < CBM_SHA256_DIGEST_LEN; i++) {
        out[i * 2] = hex[digest[i] >> 4];
        out[i * 2 + 1] = hex[digest[i] & 0x0f];
    }
    out[CBM_SHA256_HEX_LEN] = '\0';
    cbm_secure_zero(&c, sizeof(c));
    cbm_secure_zero(digest, sizeof(digest));
}

void cbm_hmac_sha256(const void *key, size_t key_len, const void *data, size_t data_len,
                     uint8_t out[CBM_SHA256_DIGEST_LEN]) {
    enum { SHA256_BLOCK_LEN = 64 };
    const uint8_t *key_bytes = (const uint8_t *)key;
    uint8_t normalized_key[CBM_SHA256_DIGEST_LEN];
    uint8_t inner_pad[SHA256_BLOCK_LEN];
    uint8_t outer_pad[SHA256_BLOCK_LEN];
    uint8_t inner_digest[CBM_SHA256_DIGEST_LEN];

    if (key_len > SHA256_BLOCK_LEN) {
        cbm_sha256_ctx key_hash;
        cbm_sha256_init(&key_hash);
        cbm_sha256_update(&key_hash, key, key_len);
        cbm_sha256_final(&key_hash, normalized_key);
        cbm_secure_zero(&key_hash, sizeof(key_hash));
        key_bytes = normalized_key;
        key_len = sizeof(normalized_key);
    }

    memset(inner_pad, 0x36, sizeof(inner_pad));
    memset(outer_pad, 0x5c, sizeof(outer_pad));
    for (size_t i = 0; i < key_len; i++) {
        inner_pad[i] ^= key_bytes[i];
        outer_pad[i] ^= key_bytes[i];
    }

    cbm_sha256_ctx inner;
    cbm_sha256_init(&inner);
    cbm_sha256_update(&inner, inner_pad, sizeof(inner_pad));
    cbm_sha256_update(&inner, data, data_len);
    cbm_sha256_final(&inner, inner_digest);

    cbm_sha256_ctx outer;
    cbm_sha256_init(&outer);
    cbm_sha256_update(&outer, outer_pad, sizeof(outer_pad));
    cbm_sha256_update(&outer, inner_digest, sizeof(inner_digest));
    cbm_sha256_final(&outer, out);

    cbm_secure_zero(&inner, sizeof(inner));
    cbm_secure_zero(&outer, sizeof(outer));
    cbm_secure_zero(normalized_key, sizeof(normalized_key));
    cbm_secure_zero(inner_pad, sizeof(inner_pad));
    cbm_secure_zero(outer_pad, sizeof(outer_pad));
    cbm_secure_zero(inner_digest, sizeof(inner_digest));
}
