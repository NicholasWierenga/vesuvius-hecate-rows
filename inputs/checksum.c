/* CRC-64/NVME checksum for complete S3 objects. Optional local accelerator. */
#include <stdint.h>
#include <stddef.h>
#ifdef _WIN32
__declspec(dllexport)
#endif
uint64_t nvme(const unsigned char *p, size_t n) {
    uint64_t tab[256], value = ~(uint64_t)0;
    for (int i=0; i<256; i++) {
        uint64_t v = i;
        for (int j=0; j<8; j++)
            v = (v >> 1) ^ ((v&1) ? UINT64_C(0x9a6c9329ac4bc9b5) : 0);
        tab[i] = v;
    }
    for(size_t i=0; i<n; i++)
        value = tab[(value^p[i]) & 255] ^ (value >> 8);
    return ~value;
}
