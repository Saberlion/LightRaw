#define _GNU_SOURCE
/* dma_heap_probe.c - how much DMA memory can one process actually get?
 *
 * The HIAI model runtime backs every model buffer with ION/DMA memory
 * (`HIAI_MR_NDTensorBuffer_CreateFromNDTensorDesc`, "RunV3 requires ION
 * backing"), and the kernel exposes those pools as DMA-BUF heaps under
 * /dev/dma_heap. When a model fails with "alloc dma memory fail" the log
 * never says whether a single allocation was too large or the pool was
 * exhausted, so this probe asks the heaps directly:
 *
 *   1. ladder   - one allocation per size, closed again at once: is there a
 *                 cap on a single buffer?
 *   2. drain    - keep allocating `chunk_mb` buffers until the heap refuses:
 *                 how much can one process hold at the same time?
 *
 * usage: dma_heap_probe [chunk_mb] [max_total_mb] [heap ...]
 *        heaps are names under /dev/dma_heap (default: system_heap)
 */
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>

/* linux/dma-heap.h (UAPI; spelled out so the build does not depend on the
 * NDK sysroot shipping the header) */
struct dma_heap_allocation_data {
    uint64_t len;
    uint32_t fd;
    uint32_t fd_flags;
};
#define DMA_HEAP_IOC_MAGIC 'H'
#define DMA_HEAP_IOCTL_ALLOC _IOWR(DMA_HEAP_IOC_MAGIC, 0x0, struct dma_heap_allocation_data)

static const uint64_t MB = 1024ULL * 1024ULL;

static void show_memview(const char *tag) {
    FILE *f = fopen("/proc/memview", "r");
    char line[256];
    printf("  [%s] ", tag);
    if (!f) {
        printf("(no /proc/memview)\n");
        return;
    }
    while (fgets(line, sizeof line, f)) {
        if (strstr(line, "DmaHeapTotalUsed") || strstr(line, "DmaHeapTotalCache"))
            printf("%s", line);
    }
    fclose(f);
    printf("\n");
}

static long mem_available_mb(void) {
    FILE *f = fopen("/proc/meminfo", "r");
    char line[128];
    long v;
    if (!f)
        return -1;
    while (fgets(line, sizeof line, f)) {
        if (sscanf(line, "MemAvailable: %ld kB", &v) == 1) {
            fclose(f);
            return v / 1024;
        }
    }
    fclose(f);
    return -1;
}

/* returns the buffer fd, or -1 (errno kept) */
static int heap_alloc(int heap_fd, uint64_t len) {
    struct dma_heap_allocation_data data;
    memset(&data, 0, sizeof data);
    data.len = len;
    if (ioctl(heap_fd, DMA_HEAP_IOCTL_ALLOC, &data) != 0)
        return -1;
    return (int)data.fd;
}

static void probe_heap(const char *name, uint64_t chunk, uint64_t max_total) {
    char path[256];
    snprintf(path, sizeof path, "/dev/dma_heap/%s", name);
    int heap = open(path, O_RDWR | O_CLOEXEC);
    printf("heap %s: ", name);
    if (heap < 0) {
        printf("open failed (%s)\n", strerror(errno));
        return;
    }
    printf("open OK, MemAvailable %ld MB\n", mem_available_mb());

    const uint64_t ladder[] = {256, 512, 1024, 1536, 1600, 1664, 1728, 1792, 1856, 1920, 1984, 2048,
                               3072, 4096};
    printf("  ladder (one buffer at a time):\n");
    for (size_t i = 0; i < sizeof ladder / sizeof ladder[0]; i++) {
        int fd = heap_alloc(heap, ladder[i] * MB);
        if (fd < 0) {
            printf("    %5llu MB: FAIL (%s)\n", (unsigned long long)ladder[i], strerror(errno));
        } else {
            printf("    %5llu MB: ok\n", (unsigned long long)ladder[i]);
            close(fd);
        }
    }

    printf("  drain (keep %llu MB buffers until the heap refuses, cap %llu MB):\n",
           (unsigned long long)(chunk / MB), (unsigned long long)(max_total / MB));
    show_memview("before");
    uint64_t total = 0;
    int held[512];
    size_t n = 0;
    while (total + chunk <= max_total && n < sizeof held / sizeof held[0]) {
        int fd = heap_alloc(heap, chunk);
        if (fd < 0) {
            printf("    refused after %llu MB in %zu buffers (%s)\n",
                   (unsigned long long)(total / MB), n, strerror(errno));
            break;
        }
        held[n++] = fd;
        total += chunk;
    }
    printf("    held %llu MB in %zu buffers, MemAvailable %ld MB\n",
           (unsigned long long)(total / MB), n, mem_available_mb());
    show_memview("held");
    for (size_t i = 0; i < n; i++)
        close(held[i]);
    show_memview("released");
    close(heap);
}

int main(int argc, char **argv) {
    uint64_t chunk = argc > 1 ? (uint64_t)strtoull(argv[1], 0, 10) * MB : 256 * MB;
    uint64_t max_total = argc > 2 ? (uint64_t)strtoull(argv[2], 0, 10) * MB : 4096 * MB;
    if (argc > 3) {
        for (int i = 3; i < argc; i++)
            probe_heap(argv[i], chunk, max_total);
    } else {
        probe_heap("system_heap", chunk, max_total);
    }
    return 0;
}
