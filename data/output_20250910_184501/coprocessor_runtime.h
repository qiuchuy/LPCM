#ifndef COPROCESSOR_RUNTIME_H
#define COPROCESSOR_RUNTIME_H
#include <stdlib.h>

void *coprocessor_alloc(size_t size) {
    return malloc(size);
}
void coprocessor_free(void *ptr) {
    free(ptr);
}
void coprocessor_sync() {
    // sync
}

#endif

